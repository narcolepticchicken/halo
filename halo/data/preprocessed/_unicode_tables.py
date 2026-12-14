"""Compact Unicode General-Category tables matching ``tokenizers`` Rust regex classes for C11 pre-tokenization."""

from __future__ import annotations

import base64
import ctypes
import zlib

# 2-level BMP nibble table: 256-byte page index + 56 * 128-byte nibble pages.
# Class IDs: 0=CRLF, 1=WS, 2=Lu/Lt, 3=Ll, 4=Lm/Lo, 5=M, 6=N, 7=Other.
_BMP_ZLIB_B85 = (
    'c-q}r>5|(v3~qYgjeDhcYblL-ACg=D?wAT6pw#FA+OdDHO)Xx(07O!xL|WFy$xQmq+O#Nw1VCKmzHslwmtKD5)z@Bs<IT6;e&^ly'
    '?yuhe;KS8NA3yly)6YKt;>)kT{${<-*6VzYc=+w3b@AQz>s1Ortey&fT>bR(FTeiw`vQ`3J%?4bS^e?n77!2a-vf&q)9wk_7MX`5'
    'z_#*mVruZg^qMBv!a?tEeQNxaJ~e%nXOJ7D24(mvrzWeiEH80#{HEuM`trQom6Z_mW;zqmm1lv>A!(jx_Gt#2;7M2j*p?v#DMxFo'
    'ujY;@OI^aIDsYNpc08iI2E1Vt=JE=)6G~SWC|#C9O3I0vT4pAR?EDrcQA}AnN)$H66PaNfS5w<|P220;g9a&dV7C1}bfa+=YM9XY'
    'g{Z|+NLm2dtX0=Eg69!h+V$0FbRb11mn_62weQDKdC($t3jrPXD{7oxLNfEL!+zNtHE%(hBfBHxEjlMj?M5j(vgt*Vjwkx1rS?>$'
    '>7$WFs9EQzb><JbmX=;n0~%j3_fvWywSbOng6N5uj7D3PHbSv}n4VNHr8n!N#7J+=&8|<sCBIDY@93F-UdiWQnmM3m{)q;K(DViL'
    'Y+?@a-=Gw<e(RgW{?^)k&8uk<uHV!1`b>}H9hs}oKh0wFAEB2MdX!i@{*_%{Oy~!LbM$0!3dtT@dKLkP82$HFIWkK80`Bj~HoJ~C'
    '!=*N3;wjHk!o>qJz0L_e0_i+tUP?!gUPzWW(7QC?;D;f{9HVV<!x|^bD1Z%a)HOChO=Dn3({^wMGx4sra<dn+N7n3$s;Pb7R=ra+'
    '5J@GNql#$Uu1=duJO?1(;*ip}srPd<`hqoP7~wzwhrt72C^LFwmxJ~Mq<9`NM9aTIw}8vY0Ru^&w7eV@hJ)UBy!XDpV7zM1_|G(h'
    'Q{=&1uUzm9;t6I5&(AK`0*_adQbb**hZz6b@Cvp~ln|zlO|3KPx0BqSjXzv=q}f${unXf`8_}nX)YZut*fjOb{?)y~g!^T617mU%'
    'Iz_bZ3MNk3k7qGXE}5E-<7$3N`2DfSoSdHKYC+W|#&I35r>nWByosH75W9IVn4V*<hPmTplE|EQz{EuRJn1hG{(E{C8E@JXw#O6n'
    'EznS$#*D{<wCU&5`b}t)tMQ?Ffa`zE^()9QZfHo`dBP!%n4IYVT^4lKrw%+#X4@>=i4C%hxf@xB(>{eq|3vGe|10)qv3!#2v2wRb'
    '7N7q!zLv?#GN(9^Eq7B4Rz?1IQ*tE}i$7a{EzBe?dv0z==@8uUDe;+P<v8TCvZou6|N75|zK*6-4HhYSNqwf<P71lSuuZJ6ur8zo'
    '8O>*N=Z>gRNBRy4D^HpJ;X<!?+Lh|FSzp5)*MafT*<6k|B%D~8dP0WXqPc+C{-_x7IcCV_<(Vi#wFkx_{;i9A7f@sw{kaDm2IY2('
    'zmJ|m9_|FyE4Ap$p`Z%wV4tw(@y<5$^?zWe{<RlKsUme9(@aas*gk4V-k+%;&wF)(^7c7#?c$O4!-q?sU~!d}p6&^-G;Wj*b{L$F'
    'h3d?vYy0uzcl^FU2re@rRkvPH$?|PZRGzDP{OGn>Ty#!au*kK7k^L_Y{bL7rqxLQ;G+$pxeVxE3pKO*VQAj!-4*oc<ljq~9zG~dQ'
    '{QqqWuLz88`p+~^{0D;y=fw'
)

# 543 sorted astral (U+10000..U+10FFFF) non-Other ranges as <III (start, end, cls).
_ASTRAL_ZLIB_B85 = (
    'c-k%3d2|)!9meq)0umssVc!)5>ryCt*b){K!2?`4M2r+6E=5@*3NED*QItgmwXJ#t0X>R<nt)YMP*a3MQI3Q~QA$e!K|ut9TLo15'
    'y}aK)=6s&>oZq}NckbM|_eN11)ncm}MNw_+V7>x-oBLuvb0!WmCvcp(5YL&b$8pq^?Gkbp-e+Eji_E`ba;uiyw@Mr>trGTKfu-g$'
    'Om4}Uay(xp>>H)TQJa)7(-zyMg#H@LvLAp0><8iy`=L10K7ljsXW;`Wo)0dwUx6Q)|Ao8EyYVyEiK@m?N46@->xLuPQj+WAvZ}6w'
    'tE-0jV%+Qe7kJ+Js2b~33-g`vR&xP9P%X^Q#)am`@oDp4@o(m5ab>lz=F7Ow{1(1z-h`XYCHTF^iY|$x9@Rt6!d&wNoM<k@dFIEk'
    '*t{O!Ge@ah%hZrlG1XiXyPJDrFLPh)YtF=6^Nlz@HC(p|ILrQioMT^zFWRrdBKtD@&i)7d(R>~+I1|-~qeeAC-xyoe2z^`3urI_7'
    '=FRxNGaulG_9eK>eh*$SM>XS%TXH7Gl$zlltA>}D)3C0&9;Q3r2%DIjVRv&c?CpFeW}36`x|&`qobCKy@Im`RTx!1zm)n=%cKaPz'
    'VLpmqx&8?}?R->=^Qq;1g1P1!aeOV$0cY6XhjZ);@hSV&SY#iiasFvub6lSm?&lKxE-l=v=kP+B^R@Zx*ADaTv19FUo}DqHw$C3N'
    'VjhYkoKN8GwZr;%;#BvYj?<kfz<IU9aVON_8rJdradn+Avld^k6ZS2}b@p3utN9na;7n9Ej#}0YeJkuxH>}waJKA@~Yt7l1s2lbj'
    'iKCq_z=xcfi}Rc*#;x|-@Du0D@F)AI9<RGzm`}l;^}Mez+kO;IujjF_!2T|r;r!irkNr%XX+H<&+CPj%_Qm*~{TAF}F2!TcRN`5W'
    '8`bAL>wBKqp?;X@h~4aaU}pU=KNtr)b1h~&lY=?-37lcR8}D{z7S6IS#JTnl<9hqIu*CkKxYd3K?zI0DcbQA^OV8~99&r939yFKZ'
    '56(ml;;4Ru(5K^7=Bu%1gRo|Q>~GG*EN2Gb0Q*9G)P6qBH!s8|%!_fEc{#pjF2?_w58*eiS&3&Gc%JEeCenS5VOn~auZ#7}>3D_t'
    'O6+Xzf?dtsF~i&k`?_X7>}TH}2ixc1b>{1Fm^pz7=f~g}`*E0We+%Af|0kScF2H-tg}A`^MYzcPBtB_gf^VBQ;0E(XEODJJxW&8;'
    'x0$!&$L5__YTk{zU1tyOvEPe(?aT47ebkWqzoFL<vm1JSaHxF(^BRWt>t?*!nemwKOd%GTi}538w&FJX?YP}sieI{BVWT*Dvr*`a'
    '@a;xn-;G#e{sRB)%t8E*ebhLPIyLrLhgpq7KNttwCor$E$HF!CYjK0~8*!t33GQ&d6pxsrCUMlfiO*ZSs)^qb*r$o#5t!{v)RdW~'
    'e(tb$(=fjRKWysv5guw9z8A{yyQX2C3rU-WeQRJ1a~h_b8)0K}Q|x5!jNO}sWA(&d=04cpoQavvXJMB8032XH5C_>OFt1rSw-va`'
    'nKf8y-i`a6KY(TCax8b|2p%z4V1+YL^Z4R+@wW}uY##br*u}mpX4v<}-u8X4zkLqom=l<AW+aZa|06E2Ux?4!FT-W_#rU(iqy?{~'
    'h2JT7wuSdYOMZ*C^tUMf-rNa$v<z$Z!c21(W;v6<DJ{b~GjOr})40m{)%cD%YQ=0Te*<F;b1m#_{sZ=C<@Led=Dyg^oQc<(voYI!'
    'b1=s~fqAX`-G#S1GZF7FPr?P}h4`fVF2SeF&)~D>=kPh_SKw;bFKf*`-#YZ)<4>)9y=~$sZWD49Om4}U6il(NiuLRpU{`ZD?Cnf{'
    '9B58pUYl^-oA4(4Vk~yw65QuZ)RudrouB3QaWt*H&k!7RxzF%Uaa7sKna+F$yZM>I<aY5hh1vEwm}@@)&kb_l!OUcv^W&&he#ot{'
    'Q@+m`%*glL?%;Dh$z$Qo<_UP`B!6q+2lgen!@d+x+E?Nalf34WIo4#KA=qQG_bm>xPhj5Uu+CV_H{Xi)I`bD?Y|fg>eLmISz<B>u'
    'pOe%0Z9gqM11I2|Y2g`Ih<~5vYn;w^(DbnH2uyAl-$zW?kHp997vt0BXK=YQWms-Lf=A31SmAsno-s!SarD2(d@ttn-~92AFJS5u'
    'UbiCt=N5(hBc3<^iocno;yAi&oxfGEi#dU#%(<9rz6~du3-J7U*V!CLlQ!GqY;z&bH!s2G&CBq`&AzUkJg;_oJ$J>?HM_i*Fx!0l'
    'Ztj`gAy35_=0D?H^E_N+UW0F#2kzl}c2CG9xOb1AYy93kVQ(DWx7Tyn7e~$Zh4;NVcHI}=_ii}MemIV{zX2zj@4$zgnTs#jFU6(y'
    'FXD3ZOZbxc6@1ma8eccRiEo?V!FOGA6K*oUj~|)0;VyG29(UhwlHF&auZq<^3w?F0X|9b8&5g08xi$85-(Hwu-v|4fvv9CE8?((r'
    'F<~BslU-*D&a;0Mm)ozvckSQ9z4rU?r2Q$Z{(0zA@zT#je;M|%?~A$iH{f*p0$gCf5MQx>4NL5|-~s!CSZ+Ry=bZTk8}1K%V{Bn='
    'iQV>xnI1UYK7qOB8*rL41vuY+AucvA!PlHwgInyk;tuo2_^~se;3xK<;)VU*&j)x;9`N@SPBG8KndV3E5%UYU+`JNt%+Vpf(+`F9'
    'YhrS{`2CKp?JvhG%~2W0FAMvoVpDSqywuzd+nYP!mFCVkwaou+xY#}_kE5&0eg0#Qa(_c&Kl>~kQXXFWa2#&G<S@^K!y&(k$?f7Z'
    '0Z-U}i>K`?@$6y0k1Cj{a0X9TID=;^oH@$<c{I$N!qZ2c!Akoxc<!jrpReQStFJ?U3{RL(;wf__{$`Gj@gMw{|5I?+F^`L%AM^Sg'
    '=h`0kvw(w+hxcMI4n6LFNlb1RpYxb^Jgjrqw{f)g+mPSDBJ(=@hdDmU^Z8`Rov@!dI>m8Lg*B^T8}p@jnYlf-H+RI2=HFo#b2sd1'
    '&cF<FAM9fuhy%?zm}4G-L(JFX_2ywX!aNd3nMdPj^B5ds&ci(OSR88}hvUrSalAPnZ!zD7x0xs6B=Z!UVZI0NHQ$f3%@5*(=0aRx'
    'UW6~0SK`a&S8%m?Ep9SLXW}UBOn6@^&vSpC_dVjSIP_|jFte&kl(8Y?ENrzg<hHo-(~yg?>_o_wIPR4D{>=P2Gk4d}^ptQfVNtt~'
    'qqt6Vnk{+1{U2uVai0'
)

_CACHE: tuple[ctypes.Array[ctypes.c_char], ctypes.Array[ctypes.c_char], int] | None = None


def get_unicode_class_buffers() -> tuple[ctypes.Array[ctypes.c_char], ctypes.Array[ctypes.c_char], int]:
    """Return ``(bmp_table_buf, astral_runs_buf, n_astral_runs)`` as pinned ctypes byte buffers."""
    global _CACHE
    if _CACHE is None:
        bmp_raw = zlib.decompress(base64.b85decode(_BMP_ZLIB_B85))
        ast_raw = zlib.decompress(base64.b85decode(_ASTRAL_ZLIB_B85))
        bmp_buf = ctypes.create_string_buffer(bmp_raw, len(bmp_raw))
        ast_buf = ctypes.create_string_buffer(ast_raw, len(ast_raw))
        _CACHE = (bmp_buf, ast_buf, len(ast_raw) // 12)
    return _CACHE
