"""Weight sync to a vLLM server: the trainer joins as rank 0 over the vendored pynccl bootstrap and streams
packed broadcasts into a layerwise reload. The vllm package is never imported."""

import logging
import re
import time
from collections.abc import Callable, Iterable
from functools import partial
from typing import NoReturn

import requests
import torch

from halo.env import env_flag, env_str, parse_flag, weight_sync_gather_ahead
from halo.models.moe.family_specs import INKLING2, INKLING2_ATTENTION_LINEARS, MUSE_SPARK
from halo.weight_sync.chunking import describe_chunk, snapshot_to_sync_device, split_co_loaded
from halo.weight_sync.clients.base import (
    CLEANUP_TIMEOUT_S,
    GENERATION_PROBE_TIMEOUT_S,
    GROUP_FORMATION_TIMEOUT_S,
    HTTP_PROBE_TIMEOUT_S,
    RESCORE_TIMEOUT_S,
    RUNTIME_ADAPTER_ROUTES_FACT,
    EngineImage,
    ServedBase,
    ServerFlags,
    WeightSyncClientBase,
    pick_launch_facts,
    unservable_bailing_model_types,
)
from halo.weight_sync.clients.server_calls import AsyncCall, announced_wait
from halo.weight_sync.expert_stream import (
    BANKS_PER_LAYER,
    EXPERT_STARTUP_SLOTS,
    EXPERT_WIRE_SLOTS,
    Bank,
    ExpertStream,
    bank_prefix,
)
from halo.weight_sync.staging import PackedChunkStager, StagedChunk
from halo.weight_sync.transport.bounded_waits import CHUNK_SYNC_TIMEOUT_S, bounded_event_sync
from halo.weight_sync.transport.packed_broadcast import PACKED_BUFFER_BYTES, PACKED_NUM_BUFFERS, broadcast_packed
from halo.weight_sync.transport.pynccl import PyNcclCommunicator, UniqueIdStore
from halo.weight_sync.transport.rendezvous import RendezvousListener

logger = logging.getLogger(__name__)

# The oldest wire this client speaks; the packed geometry rides /init_weight_transfer_engine, never an update.
_MIN_SERVER_VERSION = (0, 32, 0)
# The route's first call collects the host's environment, once.
_SERVER_INFO_TIMEOUT_S = 60.0
# docker/vllm/patches/vllm_image_identity_patch.py declares it, as ``<engine build>|<patch>,<patch>,...``; a test pins
# the two together.
_IDENTITY_KEY = "VLLM_HALO_PATCHES"
# Listed on /server_info as the server reads it; this client never reads its own environment for it.
_STRICT_TOOL_CALLING_KEY = "VLLM_ENFORCE_STRICT_TOOL_CALLING"
# Without it the server registers no runtime adapter route, and a load answers 404.
_RUNTIME_LORA_KEY = "VLLM_ALLOW_RUNTIME_LORA_UPDATING"
_TOKEN_ID_PREFIX = "token_id:"


def _embedding_split(chunk: list[tuple[str, torch.Tensor]], size: int, limit: int) -> int | None:
    """Find a decoder layer boundary where the embedding and head can each close one packed group."""
    if len(chunk) < 4 or chunk[0][0] != "model.embed_tokens.weight" or chunk[-1][0] != "lm_head.weight":
        return None
    embedding, head = chunk[0][1], chunk[-1][1]
    if embedding.ndim != 2 or embedding.shape != head.shape or embedding.nbytes <= limit:
        return None
    middle = size - embedding.nbytes - head.nbytes
    if not limit < middle <= 2 * limit or any(t.dtype != torch.bfloat16 for _, t in chunk):
        return None
    # Keep every decoder block intact. Only the independent embedding changes position.
    best, skew, prefix, previous = None, middle, 0, None
    for index, (name, tensor) in enumerate(chunk[1:-1], start=1):
        if prefix > limit:
            break
        layer = name.removeprefix("model.layers.").partition(".")[0]
        if (
            name.startswith("model.layers.")
            and layer.isdecimal()
            and layer != previous
            and middle - prefix <= limit
            and embedding.nbytes + max(prefix, middle - prefix) <= 2 * limit
            and abs(middle - 2 * prefix) < skew
        ):
            best, skew = index, abs(middle - 2 * prefix)
        previous = layer
        prefix += tensor.nbytes
    return best


class VLLMWeightSyncClient(WeightSyncClientBase):
    BACKEND_KEY = "vllm"
    BACKEND_NAME = "vLLM"
    ENGINE_RELEASE = "vLLM 0.32.0"
    # The two tags Dockerfile.vllm builds, with the engine build each one's build asserts (docker/vllm/verify_image.py).
    # Inkling 2 is served from vLLM's Inkling 2 build alone, and no other family is.
    IMAGE = EngineImage(tag="halo:vllm-0.32.0", build="0.32.0", make_target="make build-vllm")
    INKLING2_IMAGE = EngineImage(
        tag="halo:vllm-0.1.dev25249", build="0.1.dev25249+gb974b306f", make_target="make build-vllm-inkling2"
    )
    FAMILY_IMAGES = dict.fromkeys(INKLING2.model_types, INKLING2_IMAGE)
    GROUP_HOST_ENV = "VLLM_GROUP_HOST"
    REPORTS_INSTANCE_ID = True
    CHUNK_STAGER = PackedChunkStager
    _default_receivers = PACKED_NUM_BUFFERS
    _whole_layer_ep2 = False
    PACKED_DECLARATION_MULTIPLIER = 6
    PIPELINES_OPEN_DECLARATIONS = True
    PAUSE_ENDPOINT = "/pause"
    # mode=keep resumes in-flight generations under the new weights (the staleness the IS ratio corrects);
    # vLLM's default abort returns each as a fragment with an ordinary stop reason.
    PAUSE_REQUEST = {"params": {"mode": "keep"}}
    RESUME_ENDPOINT = "/resume"
    SESSION_OPEN_ENDPOINT = "/start_weight_update"
    SESSION_CLOSE_ENDPOINT = "/finish_weight_update"
    # Layerwise reload: a failed chunk also ends the engine's session, so no close can restore the model after it.
    SESSION_OPEN_UNLOADS_MODEL = True
    IMAGE_REMEDY = (
        "Serve from the toolkit's vLLM image (make build-vllm), and keep its PYTHONPATH, which loads the patches."
    )
    MOE_BACKEND_FLAG = "--moe-backend triton (VLLM_MOE_BACKEND)"
    CONTEXT_WINDOW_FLAG = "--max-model-len"
    REASONING_PARSER_FLAG = "--reasoning-parser (VLLM_REASONING_PARSER)"
    ADAPTER_LOADED_LIMIT_FLAG = "--max-cpu-loras"
    ADAPTER_BATCH_LIMIT_FLAG = "--max-loras"
    ADAPTER_FLAGS_REMEDY = (
        "Serve with --enable-lora, --max-lora-rank, --max-loras and --max-cpu-loras (VLLM_EXTRA_ARGS of the vLLM compose "
        "service)"
    )
    TOOL_PARSER_FLAG = "--enable-auto-tool-choice --tool-call-parser (VLLM_TOOL_PARSER)"
    CHAT_TEMPLATE_FLAG = "--chat-template (VLLM_CHAT_TEMPLATE)"
    # Lifted for a family whose spec lists this backend in ``adapter_sync_backends``.
    ADAPTER_SYNC_REFUSAL = (
        f"{ENGINE_RELEASE}'s decode with an adapter served ran over 5% slower than the merged weights on the model "
        f"measured, so it serves as an adapter only a family with no merged alternative that an engine run validated"
    )
    ADAPTER_NEEDS_DIRECTORY = True
    # The runtime routes, which the server takes with VLLM_ALLOW_RUNTIME_LORA_UPDATING=True.
    ADAPTER_DIRECTORY_LOAD_ROUTE = "/v1/load_lora_adapter"
    ADAPTER_UNLOAD_ROUTE = "/v1/unload_lora_adapter"
    # The executor raises at the first worker's refusal and leaves the other workers' replies queued for the next call.
    ADAPTER_REFUSED_LOAD_REMEDY = (
        ". At a tensor-parallel size above 1, restart the server before the next load, which its workers would "
        "answer with this refusal"
    )
    # The adapted names the engine's packed LoRA layers take. Inkling 2's attention projections are the linears of its
    # projection modules (transformers 5.24), and the engine packs q/k/v/r into qkvr itself.
    ADAPTER_SERVABLE_MODULES = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        *INKLING2_ATTENTION_LINEARS,
    )
    # Inkling 2's quantized experts take an adapter with Halo's source patch (docker/vllm/patches/patch_vllm_inkling2.py).
    ADAPTER_EXPERT_MODEL_TYPES = frozenset(INKLING2.model_types)
    UNSERVABLE_MODEL_TYPES = {
        "zaya": f"{ENGINE_RELEASE} ships no Zaya implementation (agent-docs/models/zaya.md)",
        "mistral4": (
            f"{ENGINE_RELEASE} registers no Mistral4ForCausalLM and maps no mistral4 model_type, so the "
            "composite loader has no class for the text tower a toolkit export writes "
            "(agent-docs/models/mistral4.md#serving)"
        ),
        "deepseek_v4": (
            f"{ENGINE_RELEASE}'s deepseek_v4 loader maps per-expert w1/w2/w3 names where the gather emits the fused pair"
        ),
        **unservable_bailing_model_types(ENGINE_RELEASE),
        **dict.fromkeys(
            MUSE_SPARK.model_types,
            f"{ENGINE_RELEASE} registers no Muse Spark class, and its transformers maps no muse_spark model_type; "
            "train it with offline GRPO, which needs no server (agent-docs/models/muse-spark.md#serving)",
        ),
    }
    # The Laguna loader registers the bias under an internal name and skips the exported hub key.
    DROPPED_BALANCING_BIAS_MODEL_TYPES = frozenset({"laguna"})
    UNENFORCEABLE_THINKING_BUDGET_MODEL_TYPES = {
        "mistral4": (
            f"{ENGINE_RELEASE} serves it with its mistral_common tokenizer, which encodes the [THINK] and [/THINK] "
            "markers as plain text while the model writes them as control tokens"
        ),
    }
    INTERRUPTED_UPDATE_STATE = (
        "a model that is part old weights and part new, with any layer that straddled the last chunk "
        "boundary materialized from UNINITIALIZED storage by the layerwise reload"
    )
    LAUNCH_FACTS = {
        "tensor_parallel_size": ("parallel_config", "tensor_parallel_size"),
        "data_parallel_size": ("parallel_config", "data_parallel_size"),
        "pipeline_parallel_size": ("parallel_config", "pipeline_parallel_size"),
        "expert_parallel": ("parallel_config", "enable_expert_parallel"),
        "max_num_seqs": ("scheduler_config", "max_num_seqs"),
        "max_num_batched_tokens": ("scheduler_config", "max_num_batched_tokens"),
        "attention_backend": ("attention_config", "backend"),
        "compilation_mode": ("compilation_config", "mode"),
        "cudagraph_mode": ("compilation_config", "cudagraph_mode"),
        "max_lora_rank": ("lora_config", "max_lora_rank"),
        "max_loras_per_batch": ("lora_config", "max_loras"),
        "max_loaded_loras": ("lora_config", "max_cpu_loras"),
    }
    _INIT_LOG = "NCCL init: inference_ws={engine_ws}, master={master}:{port}, listening on {bind}"
    _READY_LOG = "NCCL weight transfer initialized"
    FORMATION_STEP = "NCCL group formation"
    _FORMATION_FAILURE = (
        "Weight-transfer group formation failed (advertised master {master}:{port}; vLLM server {url}). If the "
        "vLLM node cannot reach that address, set {env} to an interface routable from the vLLM server (and "
        "NCCL_SOCKET_IFNAME for the data plane on multi-homed hosts)."
    )

    @classmethod
    def image_remedy(cls, model_types: Iterable[str]) -> str:
        image = cls.image_for(model_types)
        return f"Serve from {image.tag} ({image.make_target}), and keep its PYTHONPATH, which loads the patches."

    @classmethod
    def adapter_request_model(cls, base_model: str, adapter: str) -> str:
        """vLLM serves a loaded adapter under its own name."""
        return adapter

    def served_base(self) -> ServedBase:
        info = self.request(
            "GET", "/server_info", retry=True, timeout=_SERVER_INFO_TIMEOUT_S, params={"config_format": "json"}
        ).json()
        model = (info.get("vllm_config") or {}).get("model_config", {})
        return ServedBase(
            model_id=self.served_model_id(),
            path=(model.get("model") or "").rstrip("/") or None,
            revision=model.get("revision") or None,
        )

    @classmethod
    def is_adapter_missing(cls, error: str, adapter: str) -> bool:
        """Matches the engine's 404 for a request naming an adapter it does not hold."""
        return re.search(rf"The model `{re.escape(adapter)}` does not exist", error) is not None

    def read_server_flags(self) -> ServerFlags:
        info = self.request(
            "GET", "/server_info", retry=False, timeout=_SERVER_INFO_TIMEOUT_S, params={"config_format": "json"}
        ).json()
        env, config = info.get("vllm_env", {}), info.get("vllm_config")
        config = config if isinstance(config, dict) else {}
        model = config.get("model_config", {})
        build, separator, patches = str(env.get(_IDENTITY_KEY) or "").partition("|")
        engine_build = build if separator and build and patches else None
        return ServerFlags(
            # A row that names no build, or a build neither tag pins, is not an image this client's wire is checked on.
            toolkit_image=engine_build in {image.build for image in (self.IMAGE, *self.FAMILY_IMAGES.values())},
            engine_build=engine_build,
            moe_backend=config.get("kernel_config", {}).get("moe_backend"),
            reasoning_parser=config.get("structured_outputs_config", {}).get("reasoning_parser"),
            strict_tool_calling=env.get(_STRICT_TOOL_CALLING_KEY),
            captures_routing=config.get("aux_output_config", {}).get("enable_return_routed_experts"),
            dtype=model.get("dtype"),
            quantization=(model["quantization"] or "") if "quantization" in model else None,
            instance_id=config.get("instance_id"),
            pipeline_stages=config.get("parallel_config", {}).get("pipeline_parallel_size"),
            # The scale is read off config.llama_4_scaling, which only the params.json (Mistral-format) config sets.
            # The reply names the launch flag, not the format ``auto`` resolved to, so only ``mistral`` is known scaled.
            scales_llama_4_queries=model["config_format"] == "mistral" if "config_format" in model else None,
            extras={
                **pick_launch_facts(config, self.LAUNCH_FACTS),
                "enable_lora": bool(config.get("lora_config")),
                **(
                    {RUNTIME_ADAPTER_ROUTES_FACT: parse_flag(str(env[_RUNTIME_LORA_KEY])) is True}
                    if _RUNTIME_LORA_KEY in env
                    else {}
                ),
            },
        )

    def reports_sampled_token_ids(self) -> bool | None:
        """``--return-tokens-as-token-ids`` shows on no reply field but the logprobs themselves."""
        reply = self.request(
            "POST",
            "/v1/chat/completions",
            retry=True,
            timeout=GENERATION_PROBE_TIMEOUT_S,
            json={
                "model": self.served_model_id(),
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
                "logprobs": True,
            },
        ).json()
        return reply["choices"][0]["logprobs"]["content"][0]["token"].startswith(_TOKEN_ID_PREFIX)

    def accepts_tool_requests(self) -> bool | None:
        """Without a parser the renderer answers a tool-bearing request with a 400 naming it; ``tools`` needs no
        ``tool_choice``, which defaults to ``auto`` as on every rollout. Any other 400 is another fault's."""
        reply = self.request(
            "POST",
            "/v1/chat/completions",
            retry=True,
            timeout=GENERATION_PROBE_TIMEOUT_S,
            check=False,
            json={
                "model": self.served_model_id(),
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "probe",
                            "description": "Probe.",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
            },
        )
        return not (reply.status_code == 400 and "--tool-call-parser" in reply.text)

    def read_engine_layout(self, *, require: bool) -> tuple[int, int]:
        # An engine off this wire, off this image, paused or generation-wedged is reported before the group forms.
        try:
            flags = self.read_server_flags()
        except (requests.exceptions.RequestException, ValueError) as e:
            # As in the preflights, a report that cannot be read refuses nothing; a group needs the launch id, though.
            logger.warning(f"Could not read {self.base_url}/server_info, so its image goes unchecked: {e}")
            flags = None
        if require and (flags is None or flags.engine_build is None):
            # No identity row read: upstream vLLM or an unreadable report, which shows the wire it speaks by its version.
            self._check_server_version()
        if require and flags is not None:
            self._require_toolkit_image(flags)
            self._group_instance = flags.instance_id
        if require:
            self.probe_generation()
        reply = self.request("GET", "/get_world_size", retry=False, timeout=HTTP_PROBE_TIMEOUT_S).json()
        return reply["world_size"], (flags.pipeline_stages if flags else None) or 1

    def request_engine_join(
        self, master_address: str, port: int, world_size: int, rank_offset: int, group_name: str | None
    ) -> AsyncCall:
        """The engine keeps one group, so ``group_name`` has nothing to name."""
        # Receiver streams rotate independently of our ordered expert sender and dense send streams.
        limit = self._stager.buffer_size_bytes
        receivers = env_str("HALO_WEIGHT_SYNC_RECV_BUFFERS") or str(self._default_receivers)
        if receivers not in ("2", "3", "4", "6", "8"):
            raise ValueError("HALO_WEIGHT_SYNC_RECV_BUFFERS must be 2, 3, 4, 6 or 8")
        logger.info("Requesting %s vLLM receive buffers with a %d-byte packing threshold", receivers, limit)
        # Told before the store is built, as the master blocks until every worker joined.
        return self._start_collective_rpc(
            "/init_weight_transfer_engine",
            timeout=GROUP_FORMATION_TIMEOUT_S,
            json={
                "init_info": {
                    "master_address": master_address,
                    "master_port": port,
                    "rank_offset": rank_offset,
                    "world_size": world_size,
                    # Read once per connection; unset, the engine receives tensor by tensor.
                    "packed": True,
                    "packed_buffer_size_bytes": limit,
                    "packed_num_buffers": int(receivers),
                }
            },
        )

    def prepare_local_formation(
        self, master_address: str, listener: RendezvousListener, world_size: int
    ) -> Callable[[], PyNcclCommunicator]:
        self._unique_id_store = UniqueIdStore.create(host=master_address, listener=listener, world_size=world_size)
        # ncclCommInitRank blocks with no deadline, so it runs beside the engine's join, not ahead of it.
        return partial(PyNcclCommunicator, self._unique_id_store, device=self._sync_device)

    def _release_transport(self, *, at_exit: bool, peer_gone: bool = False) -> None:
        self.release_chunk_staging()
        if self._transport is not None:
            # With no __del__, a dropped communicator's ncclComm and pinned memory outlive every retired client.
            self._transport.abort()
        self._packed_streams = None
        if self._unique_id_store is not None:
            # Frees group_port; a comm thread parked in ncclCommInitRank still holds the store.
            self._unique_id_store.close()
            self._unique_id_store = None

    def _reset_transport_state(self) -> None:
        self._unique_id_store: UniqueIdStore | None = None
        # Created once on the communicator's device; flushes are serialized.
        self._packed_streams: list[torch.cuda.Stream] | None = None

    def verify_transport(self) -> None:
        self._require_communicator()

    def destroy_remote_group(self) -> None:
        try:
            with announced_wait(self.base_url, "its weight-transfer engine to shut down", CLEANUP_TIMEOUT_S):
                self.request("POST", "/shutdown_weight_transfer_engine", retry=False, timeout=CLEANUP_TIMEOUT_S)
        except Exception as e:
            logger.debug(f"Could not shut down the weight-transfer engine of {self.base_url}: {e}")

    def abort_transport(self) -> None:
        if self._transport is not None:
            self._transport.abort()

    def _reset_buffer_state(self) -> None:
        super()._reset_buffer_state()
        self._bank_template: tuple[Bank, ...] | None = None
        self._first_replay = True
        self._new_push()

    @property
    def can_replay_sync(self) -> bool:
        # A declared bulk receive is irreversible, even before the first local send returned.
        return self._unusable_reason is None and super().can_replay_sync

    def _new_push(self) -> None:
        self._observed_banks: list[Bank] = []
        self._observing = self._bank_template is None
        self._experts: ExpertStream | None = None
        self._prestaged: tuple[list, StagedChunk | None] | None = None
        self._seen_param = False
        self._defer_first = False
        self._preparing_dense = False
        self._pending_snapshot_check = False
        self._identity: AsyncCall | None = None
        self._opening: AsyncCall | None = None
        self._dense_spans: list[tuple[torch.cuda.Event, torch.cuda.Event]] | None = None
        self._dense_tail: list[tuple[str, torch.Tensor]] = []
        self._dense_batch = None
        self._dense_bytes = 0

    def start_expert_update(self) -> None:
        """Overlap HTTP startup with reshard on a learned online EP2 push. No weight is declared here."""
        if not self._whole_layer_ep2 or not self._bank_template or not self._expert_stream_eligible():
            return
        if self._unusable_reason is not None:
            raise RuntimeError(self._unusable_reason)
        if self._opening is not None or self._seen_param or self._update_open or self._chunks_sent:
            raise RuntimeError("Cannot start another vLLM update during an unfinished push")
        self._client_timing = {}
        self.verify_transport()
        # The single-shot GET and retryable pause use separate HTTP sessions. The startup
        # worker owns the probe once started, including when the trainer aborts during reshard.
        self._identity = AsyncCall(self._timed_identity_check, name="vLLM instance check")
        self._opening = AsyncCall(
            partial(self.open_engine_update, identity=self._identity), name="vLLM weight update startup"
        )
        self._identity = None
        self._add_client_timing("early_open", 1.0)

    def defer_first_expert_group(self, dense_bytes: int) -> bool:
        """Hold one layer while staging a bounded dense tail. No group may straddle this first layer."""
        bulk = self._experts
        budget = self._effective_chunk_budget()
        if (
            bulk is None
            or BANKS_PER_LAYER - 1 not in bulk.group_last
            or sum(size for _, _, size in bulk.places[:BANKS_PER_LAYER]) > budget
            or not 0 < dense_bytes <= budget
            or self._defer_first
            or self._chunks_sent
            or self._update_open
            or self._unusable_reason is not None
        ):
            return False
        if self._opening is None:
            self._identity = AsyncCall(self._timed_identity_check, name="vLLM instance check")
        self._defer_first = True
        return True

    def start_dense_preparation(self) -> None:
        """Only the HTTP worker runs in parallel. All CUDA and trainer collectives stay on the issuing thread."""
        bulk = self._experts
        if not self._defer_first or bulk is None or bulk.index != BANKS_PER_LAYER or bulk.call is not None:
            raise RuntimeError("Expected exactly one complete, undeclared expert layer before dense preparation")
        self._defer_first = False
        if self._opening is None:
            self.complete_snapshots()
            self._opening = AsyncCall(
                partial(self._start_engine_update, identity=self._identity), name="vLLM weight update startup"
            )
            self._identity = None
        else:
            # Dense staging has its own ready event. Check the first layer after submitting
            # those copies and before posting the irreversible receive.
            self._pending_snapshot_check = True
        self._preparing_dense = True

    def dense_wire_parts(self, params, live) -> list[tuple[torch.Tensor, ...]] | None:
        """Accept current dense registrations as metadata only. Each parameter supplies fresh local byte spans."""
        bulk = self._experts
        if (
            not self._preparing_dense
            or not self._whole_layer_ep2
            or bulk is None
            or bulk.limit != self._stager.buffer_size_bytes
            or bulk.group_sizes[-1] <= bulk.limit
            or any(t.device != self._sync_device or not t.ndim or not t.is_contiguous() for _, t in params)
        ):
            return None
        size = sum(t.nbytes for _, t in params)
        if self._dense_tail or size > self._effective_chunk_budget():
            raise RuntimeError("Invalid dense batch or weight-sync staging budget exceeded")
        self._dense_tail, self._dense_bytes = list(params), size
        parts = []
        self._dense_batch = parts, live
        return parts

    def _open_update(self) -> None:
        # A changed export or an oversized tail can take the ordinary flush path after startup.
        self._join_open()
        super()._open_update()

    def _join_open(self) -> None:
        opening = self._opening
        if opening is None:
            return
        waiting = time.perf_counter()
        try:
            opening.wait(timeout=CHUNK_SYNC_TIMEOUT_S)
        except BaseException as exc:
            # A timed-out POST may still take effect. Never issue a competing close or resume.
            if exc is not opening.error:
                self._mark_unusable()
                self.abort_transport()
            raise
        finally:
            self._opening = None
        self._update_open = True
        self._add_client_timing("open_wait_ms", (time.perf_counter() - waiting) * 1e3)

    def finish_dense_preparation(self) -> AsyncCall | None:
        """Stage the dense tail. Return an unfinished open so the trainer can fill unused wire slots."""
        bulk = self._experts
        if not self._preparing_dense or self._opening is None or not self._dense_tail or bulk is None:
            raise RuntimeError("Missing vLLM startup or dense snapshots")
        self._preparing_dense = False
        started = time.perf_counter()
        _, held = split_co_loaded(self._dense_tail, self._co_load_groups)
        if held:
            raise RuntimeError("Prepared dense tail is missing co-loaded partners")
        if self._dense_batch is None:
            staged = self._stage_dense_chunk(self._dense_tail)
        else:
            self.prepare_chunk_send(self._dense_tail)
            parts, live = self._dense_batch
            split = _embedding_split(self._dense_tail, self._dense_bytes, bulk.limit)
            if split is not None:
                self._dense_tail.insert(split - 1, self._dense_tail.pop(0))
                parts.insert(split - 1, parts.pop(0))
            staged = self._stager.stage_dense(self._dense_tail, parts, live)
            parts.clear()
            self._add_client_timing("direct_dense", 1.0)
        if staged is not None:
            # End-of-declaration would otherwise flush a short expert group. Appending names would change its size.
            if bulk.limit == self._stager.buffer_size_bytes and bulk.group_sizes[-1] > bulk.limit:
                bulk.attach_tail(self._dense_tail, staged)
                self._add_client_timing("combined_update", 1.0)
            else:
                self._prestaged = (self._dense_tail, staged)
            self._add_client_timing("prestage_dense_ms", (time.perf_counter() - started) * 1e3)
        if self._whole_layer_ep2 and self._opening.is_alive():
            return self._opening
        self.send_first_expert_layer()
        return None

    def send_first_expert_layer(self) -> None:
        """Join startup at the first declaration, after staging and before any wire slot is reused."""
        bulk = self._experts
        layer = self.drain_param_buffer()
        if len(layer) != BANKS_PER_LAYER:
            raise RuntimeError("Incomplete first expert layer after dense preparation")
        start = 0
        for last in bulk.group_last:
            self._transmit_chunk(layer[start : last + 1])
            start = last + 1
            if start == BANKS_PER_LAYER:
                break

    def prestage_pending_tail(self) -> None:
        """Asynchronously pack pending dense tail onto CUDA staging stream before rank consensus."""
        bulk = self._experts
        if self._dense_tail:
            if self._param_buffer or bulk is None or bulk.sent != len(bulk.banks) or bulk.call is None:
                raise RuntimeError("Cannot attach a prepared dense tail before every expert group is queued")
            if bulk.tail is not None:
                raise RuntimeError("Combined dense tail was not queued with the final expert group")
            self._param_buffer, self._buffered_bytes = self._dense_tail, self._dense_bytes
            self._dense_tail, self._dense_bytes = [], 0
        if (
            not self._update_open
            or bulk is None
            or bulk.call is None
            or bulk.sent != len(bulk.banks)
            or not self._owns_stager
            or self._sync_device is None
            or self._sync_device.type != "cuda"
            or self._prestaged is not None
            or not self._param_buffer
        ):
            return
        chunk, held = split_co_loaded(self._param_buffer, self._co_load_groups)
        if not chunk or held:
            return
        if self._snapshot_event is not None and torch.cuda.is_available():
            torch.cuda.current_stream(self._sync_device).wait_event(self._snapshot_event)
        timed = env_flag("HALO_WEIGHT_SYNC_TIMING_LOG")
        t0 = time.perf_counter() if timed else 0.0
        staged = self._stage_dense_chunk(chunk)
        if staged is not None:
            # Match the exact tail list identity passed by UpdateStream._close_update(self._param_buffer).
            key_chunk = self._param_buffer if len(chunk) == len(self._param_buffer) else chunk
            self._prestaged = (key_chunk, staged)
            if timed:
                self._add_client_timing("prestage_dense_ms", (time.perf_counter() - t0) * 1e3)

    def _expert_stream_eligible(self) -> bool:
        return bool(
            self._owns_stager
            and self._sync_device is not None
            and self._sync_device.type == "cuda"
            and not self._co_load_groups
            and self._effective_chunk_budget() >= 3 * PACKED_BUFFER_BYTES
        )

    def _new_expert_stream(self) -> ExpertStream:
        limit = self._stager.buffer_size_bytes
        if self._whole_layer_ep2:
            budget = self._effective_chunk_budget()
            available = wire_budget = 0
            if self._transport is not None and torch.cuda.is_available() and not env_str("HALO_WEIGHT_SYNC_CHUNK_MB"):
                # Leave room for the dense snapshots and their packed copy. The allocator may
                # already hold the previous push's ring, which CUDA counts as used memory.
                device = self._sync_device
                free, _ = torch.cuda.mem_get_info(device)
                available = free + torch.cuda.memory_reserved(device)
                wire_budget = available - torch.cuda.memory_allocated(device) - 2 * budget
            automatic = not env_str("HALO_WEIGHT_SYNC_GATHER_AHEAD")
            cap = EXPERT_STARTUP_SLOTS
            if not automatic:
                cap = min(cap, max(EXPERT_WIRE_SLOTS, weight_sync_gather_ahead() + 1))
            stream = ExpertStream(
                self._bank_template, limit, layer_budget=budget, wire_budget=wire_budget, max_slots=cap
            )
            if automatic and stream.whole_layers:
                stream.online_depth = EXPERT_WIRE_SLOTS
                if stream.peer_capacity:
                    # The IPC allocation outlives the sync. Leave the allocator room to reach
                    # the trainer's observed peak again, even when it exceeds the dense reserve.
                    spare = max(0, available - torch.cuda.max_memory_allocated(self._sync_device))
                    stream.peer_capacity = min(stream.peer_capacity, spare // max(stream.group_sizes))
            self._add_client_timing("sender_depth", float(stream.online_depth or len(stream.slots)))
        elif limit < PACKED_BUFFER_BYTES:
            stream = ExpertStream(self._bank_template, limit, slots=2 * EXPERT_WIRE_SLOTS)
        else:
            stream = ExpertStream(self._bank_template)
        stream.device = self._sync_device
        self._add_client_timing("sender_slots", float(len(stream.slots)))
        if self._first_replay:
            logger.info("Streaming %d expert tensors in one vLLM declaration", len(self._bank_template))
            self._first_replay = False
        return stream

    def begin_expert_wire(self) -> ExpertStream | None:
        """The expert stream of the push about to start, before its first tensor, so the trainer can gather the banks
        straight into the wire slots (:meth:`ExpertStream.wire_target`). ``None`` on the push that learns the template
        and wherever the stream would not be used; the push is correct either way, as a gather that lands elsewhere
        is copied by the pack."""
        if self._seen_param or self._experts is not None or not self._bank_template:
            return None
        if not self._expert_stream_eligible():
            return None
        self._experts = self._new_expert_stream()
        return self._experts

    def record_peer_window(self) -> None:
        """Report the actual sender window after the two trainers have agreed on IPC."""
        if self._experts.timed:
            self._client_timing["sender_slots"] = float(len(self._experts.slots))
            self._client_timing["sender_depth"] = float(self._experts.online_depth)

    def relearn_expert_wire(self) -> None:
        """A changed layer list can use ordinary chunks until a complete push proves the new order."""
        if self._seen_param or self._experts is None or self._experts.call is not None:
            raise RuntimeError("Cannot replace the expert layout after sending has started")
        self._experts = self._bank_template = None
        self._observing = True

    @property
    def last_expert_timing(self) -> dict[str, float]:
        """Host and CUDA-event spans of the last expert stream, in ms; empty without ``HALO_WEIGHT_SYNC_TIMING_LOG``."""
        return dict(getattr(self, "_expert_timing", {}))

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
        if self._preparing_dense:
            # Independent of the first expert group's snapshots. The last expert's snapshot
            # event on this same stream will also cover all of these copies at close.
            budget = self._effective_chunk_budget()
            if self._dense_bytes + weights.nbytes > budget:
                raise RuntimeError("Dense snapshots exceeded the weight-sync staging budget")
            snapshot = snapshot_to_sync_device(
                name,
                weights,
                device=self.sync_device,
                buffered_bytes=0,
                budget=budget,
                flush=self.flush_chunk,
                owned=owned,
            )
            self._dense_tail.append((name, snapshot))
            self._dense_bytes += snapshot.nbytes
            return
        if not self._seen_param:
            self._seen_param = True
            self._expert_timing = {}
            if self._opening is None:
                self._client_timing = {}
            self._last_expert_send_intervals = []
            eligible = self._expert_stream_eligible()
            self._observing &= eligible
            if eligible and self._bank_template and self._experts is None:
                self._experts = self._new_expert_stream()
        if self._observing:
            if ".mlp.experts." in name:
                self._observed_banks.append(Bank.describe(name, weights))
            else:
                self._observing = False

        bulk = self._experts
        if bulk is None or bulk.index == len(bulk.banks):
            if bulk is not None and bulk.tail is not None:
                raise RuntimeError(f"Unexpected parameter after the combined vLLM declaration: {name!r}")
            super().update_named_param(name, weights, owned=owned)
            return
        bank = Bank.describe(name, weights)
        if bank != bulk.banks[bulk.index] and bulk.call is None:
            # A different export before the first declaration can safely continue on the ordinary path.
            self._experts = None
            self._bank_template = ()
            super().update_named_param(name, weights, owned=owned)
            return
        if bank != bulk.banks[bulk.index]:
            self._fail_experts()
            raise RuntimeError(f"Changed expert declaration at {name!r}")
        if weights.nbytes > self._effective_chunk_budget() - self.buffered_bytes:
            raise RuntimeError("Expert bank exceeds the declared staging budget")
        super().update_named_param(name, weights, owned=owned)
        if bulk.advance(bank, self.buffered_bytes) and not self._defer_first:
            self.flush_chunk()

    def _broadcast_chunk(self, chunk: list[tuple[str, torch.Tensor]], final: bool) -> None:
        bulk = self._experts
        if bulk is None or bulk.sent == len(bulk.banks):
            if bulk is None:
                super()._broadcast_chunk(chunk, final)
                return
            # The experts are all on the wire. Queue the dense chunk's staging copies first, so they run while the
            # engine finishes the expert declaration; its ACK is waited on before the first ordinary declaration.
            try:
                if self._prestaged is None or self._prestaged[0] is not chunk:
                    self._prestaged = (chunk, self._stage_dense_chunk(chunk))
            except BaseException:
                self._fail_experts()
                raise
            try:
                self._drain_experts()
                super()._broadcast_chunk(chunk, final)
            finally:
                self._prestaged = None
            return
        try:
            self.prepare_chunk_send(chunk)
            group = self._require_communicator()
            wire = bulk.pack(chunk, group, ready=self._snapshot_event)
            if bulk.call is None:
                payload = bulk.update_payload()
                if self._pending_snapshot_check:
                    checking = time.perf_counter()
                    self.complete_snapshots()
                    self._pending_snapshot_check = False
                    self._add_client_timing("first_snapshot_wait_ms", (time.perf_counter() - checking) * 1e3)
                self._join_open()
                bulk.measure_prefill()
                bulk.call = self._start_collective_rpc("/update_weights", timeout=CHUNK_SYNC_TIMEOUT_S, json=payload)
            if bulk.call.error is not None:
                raise bulk.call.error
            bulk.queue(wire, group, self._packed_streams[0])
            if bulk.tail is not None and bulk.sent == len(bulk.banks):
                # Continue on the same stream before returning to trainer bookkeeping.
                if bulk.call.error is not None:
                    raise bulk.call.error
                if bulk.timed:
                    self._dense_spans = []
                self.send_staged(bulk.tail)
                self._dense_tail, self._dense_bytes = [], 0
        except BaseException:
            # A failed open or local pack has not posted a receive. Let abort close an
            # empty session. Once declared the engine can be blocked inside the collective.
            if bulk.call is not None:
                self._fail_experts()
            raise

    def _drain_experts(self) -> None:
        if self._experts is not None:
            try:
                self._experts.drain(self._require_communicator())
            except BaseException:
                self._fail_experts()
                raise
            self._expert_timing = self._experts.report()
            self._last_expert_send_intervals = list(self._experts.send_intervals)
            if self._experts.timed and self._experts.tail is None:
                self._dense_spans = []
            self._experts = None

    def complete_snapshots(self) -> None:
        """Bound snapshot completion on an open stream so a GPU-fenced expert broadcast stall still triggers the
        transport abort within ``CHUNK_SYNC_TIMEOUT_S`` instead of blocking indefinitely inside ``Event.synchronize()``."""
        bulk = self._experts
        if bulk is not None and bulk.tail is not None and bulk.sent == len(bulk.banks) and not self._param_buffer:
            # The ordered broadcasts wait on these snapshots. drain() checks every
            # reader under the transport deadline before the engine can close.
            return
        if self._snapshot_event is not None and bulk is not None and self._transport is not None:
            bounded_event_sync(
                self._snapshot_event,
                CHUNK_SYNC_TIMEOUT_S,
                "weight-sync snapshots",
                abort=self.abort_transport,
            )
            return
        super().complete_snapshots()

    def _finish_engine_update(self, tail: list[tuple[str, torch.Tensor]]) -> None:
        if not tail:
            # On a missing ACK the RPC can still be live. Leave the failed engine paused without racing a close.
            self._drain_experts()
        super()._finish_engine_update(tail)

    def release_send_buffers(self) -> None:
        if self._dense_batch is not None and self._owns_stager:
            self._stager.retire_dense()
        else:
            super().release_send_buffers()

    def resume_engine(self) -> None:
        timed = env_flag("HALO_WEIGHT_SYNC_TIMING_LOG")
        t0 = time.perf_counter() if timed else 0.0
        super().resume_engine()
        if timed:
            self._add_client_timing("resume_ms", (time.perf_counter() - t0) * 1e3)

    def _fail_experts(self) -> None:
        self._mark_unusable()
        self.abort_transport()
        self._experts = None

    def finish_weight_update(self) -> None:
        if self._defer_first or self._preparing_dense or self._dense_tail:
            raise RuntimeError("Cannot close an update with unfinished dense preparation")
        if self._opening is not None and not self._seen_param:
            raise RuntimeError("No weights arrived for the pending vLLM update")
        bulk = self._experts
        if bulk is not None and bulk.index == 0 and bulk.call is None:
            # Opened by begin_expert_wire for a push that never reached its first bank: nothing was declared.
            bulk = self._experts = None
        if bulk is not None and bulk.index != len(bulk.banks):
            # An unfinished stream never closes as success, and sends no tail first.
            self._drain_experts()
        super().finish_weight_update()
        if self._dense_spans and all(end.query() for _, end in self._dense_spans):
            self._add_client_timing("dense_send_cuda_ms", sum(a.elapsed_time(b) for a, b in self._dense_spans))
            self._add_client_timing("dense_groups", float(len(self._dense_spans)))
        if self._bank_template is None:
            self._bank_template = bank_prefix(self._observed_banks)
            if not self._bank_template:
                logger.info("Using ordinary vLLM chunks. First eligible expert banks: %s", self._observed_banks[:4])
        self._new_push()

    def abort_weight_update(self) -> None:
        if self._identity is not None:
            self._identity.join(CHUNK_SYNC_TIMEOUT_S)
        if self._opening is not None:
            try:
                self._join_open()
            except Exception as exc:
                logger.warning("Failed to open the interrupted vLLM update: %s", exc)
        if self._experts is not None and self._experts.call is not None:
            self._fail_experts()
        # An empty abort closes the session without sending the discarded snapshots.
        # Do not wait unboundedly on the same event that may have timed out above.
        if self._update_open and self.can_replay_sync:
            self._snapshot_event = None
        self._new_push()
        super().abort_weight_update()

    def prepare_chunk_send(self, chunk: list[tuple[str, torch.Tensor]]) -> None:
        """Everything that can refuse the chunk runs first, as the RPC holds the engine in its collective."""
        communicator = self._require_communicator()
        device = communicator.device
        if self._packed_streams is None and torch.device(device).type == "cuda":
            with torch.cuda.device(device):
                self._packed_streams = [torch.cuda.Stream() for _ in range(PACKED_NUM_BUFFERS)]
        # A copy made on a pack stream would stay in that stream's pool, so the producer copies nothing.
        misplaced = [name for name, param in chunk if param.device != device]
        if misplaced:
            raise RuntimeError(
                f"Weight-sync snapshots {misplaced} are not on the sync device {device}: every snapshot is "
                f"taken there once init_communicator ran."
            )

    def declare_chunk(self, chunk: list[tuple[str, torch.Tensor]], final: bool) -> AsyncCall:
        """``final`` is unused, as this engine closes with its own ``/finish_weight_update``. vLLM replies once it has
        received the chunk, so the RPC is bounded by the chunk's own deadline."""
        names, dtype_names, shapes = describe_chunk(chunk)
        return self._start_collective_rpc(
            "/update_weights",
            timeout=CHUNK_SYNC_TIMEOUT_S,
            json={"update_info": {"names": names, "dtype_names": dtype_names, "shapes": shapes}},
        )

    def stage_chunk_for_send(self, chunk: list[tuple[str, torch.Tensor]]) -> StagedChunk | None:
        pending = self._prestaged
        if pending is not None and pending[0] is chunk:
            self._prestaged = None
            return pending[1]
        return self._stage_dense_chunk(chunk)

    def _stage_dense_chunk(self, chunk: list[tuple[str, torch.Tensor]]) -> StagedChunk | None:
        if (
            not chunk
            or self._transport is None
            or self._sync_device is None
            or self._sync_device.type != "cuda"
            or not all(param.is_cuda for _, param in chunk)
        ):
            return None
        self.prepare_chunk_send(chunk)
        return self._stager.stage(chunk)

    def send_staged(self, staged: StagedChunk) -> None:
        def _record_slot_read(slot_idx: int, stream: torch.cuda.Stream) -> None:
            done = torch.cuda.Event()
            done.record(stream)
            staged.add_slot_reader(slot_idx, done)

        broadcast_packed(
            staged.wire,
            group=self._transport,
            streams=self._packed_streams,
            ready=staged.ready,
            on_buffer_queued=_record_slot_read,
            continuing=self._experts is not None and self._experts.tail is staged,
            **({"spans": self._dense_spans} if self._dense_spans is not None else {}),
        )
        logger.debug(f"Streamed {len(staged.wire)} packed buffers to vLLM")

    def _fail_chunk(self, error: Exception, declared: AsyncCall) -> NoReturn:
        self._raise_if_server_failed(error, declared)
        raise error

    def score_completion_logprobs(
        self, prompt_ids: list[int], completion_ids: list[int], timeout: float = RESCORE_TIMEOUT_S
    ) -> list[float]:
        """One prefill through the completions ``prompt_logprobs`` echo, the raw (pre-sampler) distribution."""
        adapter = self.adapter_source() if self.adapter_source is not None else None
        body = {
            "model": adapter or self.served_model_id(),
            "prompt": list(prompt_ids) + list(completion_ids),
            "max_tokens": 1,
            "prompt_logprobs": 0,
            "temperature": 0.0,
        }
        resp = self.request("POST", "/v1/completions", retry=True, timeout=timeout, json=body)
        entries = resp.json()["choices"][0]["prompt_logprobs"]
        expected = len(prompt_ids) + len(completion_ids)
        if entries is None or len(entries) != expected:
            raise ValueError(
                f"{self.BACKEND_NAME} returned {None if entries is None else len(entries)} prompt log-probs "
                f"for a {expected}-token sequence"
            )
        # Keyed by the token id (as a string); the actual token is always present at prompt_logprobs=0.
        return [
            float(entry[str(tok)]["logprob"])
            for tok, entry in zip(completion_ids, entries[len(prompt_ids) :], strict=True)
        ]

    def _require_toolkit_image(self, flags: ServerFlags) -> None:
        """A group forms only for a family whose full weights push, and each of those is served from :attr:`IMAGE`: a
        family in :attr:`FAMILY_IMAGES` is served as an adapter over a base no push carries."""
        if flags.engine_build is not None and flags.engine_build != self.IMAGE.build:
            raise RuntimeError(
                f"vLLM server {self.base_url} reports the toolkit image of engine build {flags.engine_build!r}, and a "
                f"weight-sync group forms only with {self.IMAGE.tag}, whose engine build {self.IMAGE.build!r} this "
                f"client's wire is checked against. {self.IMAGE_REMEDY}"
            )
        super()._require_toolkit_image(flags)

    def _check_server_version(self) -> None:
        body = self.request("GET", "/version", retry=False, timeout=HTTP_PROBE_TIMEOUT_S).json()
        reported = body.get("version") if isinstance(body, dict) else None
        match = re.match(r"(\d+)\.(\d+)\.(\d+)", str(reported)) if reported is not None else None
        if match is None or tuple(int(part) for part in match.groups()) < _MIN_SERVER_VERSION:
            minimum = ".".join(map(str, _MIN_SERVER_VERSION))
            raise RuntimeError(
                f"vLLM server {self.base_url} runs vLLM {reported!r}; this client speaks the weight-transfer "
                f"protocol of vLLM >= {minimum}, which carries the packed geometry on "
                f"/init_weight_transfer_engine. Serve from the toolkit's vLLM image (make build-vllm)."
            )

    def _read_paused(self) -> bool:
        try:
            resp = self.request("GET", "/is_paused", retry=False, timeout=HTTP_PROBE_TIMEOUT_S, check=False)
            return resp.status_code == 200 and bool(resp.json()["is_paused"])
        except (requests.exceptions.RequestException, ValueError, KeyError) as e:
            logger.debug(f"Could not read pause state from {self.base_url}: {e}")
            return False

    def _require_communicator(self) -> PyNcclCommunicator:
        if self._transport is None:
            raise RuntimeError("Call init_communicator() first")
        if self._transport.aborted:
            raise RuntimeError(
                f"The weight-sync NCCL communicator for {self.base_url} was aborted by a failed "
                f"collective and cannot be reused — reconnect the client before syncing again."
            )
        return self._transport
