"""Fused GDN state recurrence and output.

The live state is FP32. Independent heads share persistent blocks, and each
head advances chunks in order. Public output uses B/H/S/V. The decay is
scalar per chunk, replicated only in the internal state-update operand.
"""
import tilelang
from tilelang import language as T
from .common import CONFIG, FLAGS, event

# V-side UB byte offsets (annotated; 196352 B planner budget, 196608 physical)
LV_ = 0                                    # [DEPTH, K/2, V], at most 128 KiB
T1_ = 131072                               # uf / broad / update (16 KiB)
T2_ = 147456                               # wsf / updateb      (16 KiB)
T3_ = 163840                               # ub / typed         (8 KiB)
T4_ = 172032                               # wsb (8 KiB) + gate_row (256 B)
GATE_ = T4_ + 8192


@tilelang.jit(out_idx=[], pass_configs=CONFIG, compile_flags=FLAGS,
              target='ascendc', platform='A2')
def epilogue(B, S, H, K, V, HAS_INIT=1, STORE_FINAL=1, NAIC=20, DEPTH=4):
    C = 64
    NC = (S + C - 1) // C
    NH = B * H
    DEPTH = min(DEPTH, (NH + NAIC - 1) // NAIC)
    HI = bool(HAS_INIT)
    SF = bool(STORE_FINAL)
    TAIL_LAST = NC - 1 if (S % C) != 0 else -1
    KH = K // 2

    @T.macro(hygienic=False)
    def c_predict(c,s,HI,C,K,V):
        if c+s > 0:
            event('MTE1','MTE2')
        if HI:
            T.copy(W[hb,hh2,c,0:C,0:K],wl)
            T.copy(QG[hb,hh2,c,0:C,0:K],ql)
            T.wait_cross_flag(s*4+3)
            T.copy(history[hb,hh2,c,0:K,0:V],sl)
            event('MTE2','MTE1')
            event('M','MTE1')
            T.copy(wl,wa)
            T.copy(ql,qa)
            T.copy(sl,wb)
            event('MTE1','M')
            event('FIX','M')
            T.mma(wa,wb,qs[s,0:C,0:V],init=True)
            event('M','FIX')
            T.copy(qs[s,0:C,0:V],WS[hh,slot,0:C,0:V])
            T.set_cross_flag('FIX',s*4)
            event('FIX','M')
            T.mma(qa,wb,qs[s,0:C,0:V],init=True)
        else:
            if c>0:
                T.copy(W[hb,hh2,c,0:C,0:K],wl)
                T.copy(QG[hb,hh2,c,0:C,0:K],ql)
                T.wait_cross_flag(s*4+3)
                T.copy(history[hb,hh2,c,0:K,0:V],sl)
                event('MTE2','MTE1')
                event('M','MTE1')
                T.copy(wl,wa)
                T.copy(ql,qa)
                T.copy(sl,wb)
                event('MTE1','M')
                event('FIX','M')
                T.mma(wa,wb,qs[s,0:C,0:V],init=True)
                event('M','FIX')
                T.copy(qs[s,0:C,0:V],WS[hh,slot,0:C,0:V])
                T.set_cross_flag('FIX',s*4)
                event('FIX','M')
                T.mma(qa,wb,qs[s,0:C,0:V],init=True)

    @T.macro(hygienic=False)
    def c_finish(c,s,HI,C,K,V,KH,TAIL_LAST,DEPTH):
        event('MTE1','MTE2')
        T.wait_cross_flag(s*4+1)
        T.copy(KG[hb,hh2,c,0:C,0:K],kl)
        T.copy(AQ[hb,hh2,c,0:C,0:C],al)
        T.copy(residual[hb,hh2,c,0:C,0:V],vl)
        event('MTE2','MTE1')
        event('M','MTE1')
        if DEPTH == 1:
            T.copy(kl, ka_full, transpose=True)
        else:
            T.copy(kl[0:C,0:KH],ka1,transpose=True)
            T.copy(kl[0:C,KH:K],ka2,transpose=True)
        T.copy(vl,kb)
        T.copy(al,aa)
        event('MTE1','M')
        event('FIX','M')
        if HI:
            T.mma(aa,kb,qs[s,0:C,0:V],init=False)
        else:
            if c>0:
                T.mma(aa,kb,qs[s,0:C,0:V],init=False)
            else:
                T.mma(aa,kb,qs[s,0:C,0:V],init=True)
        event('M','FIX')
        if c == TAIL_LAST:
            T.copy(qs[s,0:C,0:V],OS[hh,0:C,0:V])
        else:
            T.copy(qs[s,0:C,0:V],out[hb,hh2,c*C:(c+1)*C,0:V])
        event('FIX','M')
        # Single-head blocks can reuse output L0C for the full K update.
        # Multi-head blocks keep other predictions live and use split updates.
        if DEPTH == 1:
            T.mma(ka_full, kb, state_acc, init=True)
            event('M','FIX')
            T.copy(state_acc, UPD[hh,slot,0:K,0:V])
        else:
            T.mma(ka1,kb,qs[s,0:C,0:V],init=True)
            event('M','FIX')
            T.copy(qs[s,0:C,0:V],UPD[hh,slot,0:KH,0:V])
            event('FIX','M')
            T.mma(ka2,kb,qs[s,0:C,0:V],init=True)
            event('M','FIX')
            T.copy(qs[s,0:C,0:V],UPD[hh,slot,KH:K,0:V])
        T.set_cross_flag('FIX',s*4+2)

    @T.macro(hygienic=False)
    def v_hist0(s, K, V, KH):
        T.copy(INIT[hb, hh2, vid * KH:(vid + 1) * KH, 0:V], live[s,0:KH,0:V])
        event('MTE2', 'V')
        T.tile.cast(typed, live[s,0:KH,0:V], 'CAST_RINT', KH * V)
        event('V', 'MTE3')
        T.copy(typed, history[hb,hh2,0,vid*KH:(vid+1)*KH,0:V])
        event('MTE3', 'V')
        T.set_cross_flag('MTE3', s * 4 + 3)

    @T.macro(hygienic=False)
    def v_residual(c, s, HI, C, V):
        if c + s > 0:
            event('V', 'MTE2')
            event('MTE3', 'MTE2')
        T.copy(U[hb, hh2, c, vid * 32:(vid + 1) * 32, 0:V], ub)
        if HI:
            T.wait_cross_flag(s * 4 + 0)
            T.copy(WS[hh, slot, vid * 32:(vid + 1) * 32, 0:V], wsb)
        else:
            if c > 0:
                T.wait_cross_flag(s * 4 + 0)
                T.copy(WS[hh, slot, vid * 32:(vid + 1) * 32, 0:V], wsb)
        event('MTE2', 'V')
        T.tile.cast(uf, ub, 'CAST_NONE', 32 * V)
        if HI:
            T.tile.cast(wsf, wsb, 'CAST_NONE', 32 * V)
            T.tile.sub(uf, uf, wsf)
        else:
            if c > 0:
                T.tile.cast(wsf, wsb, 'CAST_NONE', 32 * V)
                T.tile.sub(uf, uf, wsf)
        T.tile.cast(ub, uf, 'CAST_RINT', 32 * V)
        event('V', 'MTE3')
        T.copy(ub, residual[hb, hh2, c, vid * 32:(vid + 1) * 32, 0:V])
        T.set_cross_flag('MTE3', s * 4 + 1)
    @T.macro(hygienic=False)
    def v_update(c,s,HI,SF,NC,C,K,V,KH,TAIL_LAST,S):
        # Same recurrence and state precision; independent heads overlap.
        event('V','MTE2')
        event('MTE3','MTE2')
        # Common recurrence: a live state exists with INIT or after chunk zero.
        if HI:
            T.copy(GLAST[hb, hh2, c, vid * KH:(vid + 1) * KH], gate_row)
            event('MTE2', 'V')
            T.tile.exp(gate_row, gate_row)
            event('V', 'S')
            decay = gate_row[0]
            event('S', 'V')
            T.tile.mul(live[s,0:KH,0:V], live[s,0:KH,0:V], decay)
        else:
            if c > 0:
                T.copy(GLAST[hb, hh2, c, vid * KH:(vid + 1) * KH], gate_row)
                event('MTE2', 'V')
                T.tile.exp(gate_row, gate_row)
                event('V', 'S')
                decay = gate_row[0]
                event('S', 'V')
                T.tile.mul(live[s,0:KH,0:V], live[s,0:KH,0:V], decay)
        T.wait_cross_flag(s * 4 + 2)   # unconditional: also orders OS scratch
        # Common update, including the last chunk, independent of STORE_FINAL.
        event('V', 'MTE2')
        T.copy(UPD[hh,slot,vid*KH:(vid+1)*KH,0:V], updateb)
        event('MTE2', 'V')
        T.tile.cast(update, updateb, 'CAST_NONE', KH * V)
        if HI:
            T.tile.add(live[s,0:KH,0:V], live[s,0:KH,0:V], update)
        else:
            if c > 0:
                T.tile.add(live[s,0:KH,0:V], live[s,0:KH,0:V], update)
            else:
                T.copy(update, live[s,0:KH,0:V])
        event('V', 'MTE2')
        if c == TAIL_LAST:
            T.copy(OS[hh, vid * 32:(vid + 1) * 32, 0:V], uf)
            event('MTE2', 'V')
            T.tile.cast(ub, uf, 'CAST_RINT', 32 * V)
            event('V', 'MTE3')
            for i in T.serial(32):
                if c * C + vid * 32 + i < S:
                    T.copy(ub[i, 0:V], out[hb, hh2, c * C + vid * 32 + i, 0:V])
            event('MTE3', 'V')
        if c + 1 < NC:
            event('MTE3', 'V')
            T.tile.cast(typed, live[s,0:KH,0:V], 'CAST_RINT', KH * V)
            event('V', 'MTE3')
            T.copy(typed, history[hb,hh2,c+1,vid*KH:(vid+1)*KH,0:V])
            event('MTE3', 'V')
            T.set_cross_flag('MTE3', s * 4 + 3)
        elif SF:
            event('V', 'MTE3')
            T.copy(live[s,0:KH,0:V], final[hb, hh2, vid * KH:(vid + 1) * KH, 0:V])

    @T.prim_func
    def main(W: T.Tensor([B, H, NC, C, K], 'float16'),
             U: T.Tensor([B, H, NC, C, V], 'float16'),
             KG: T.Tensor([B, H, NC, C, K], 'float16'),
             QG: T.Tensor([B, H, NC, C, K], 'float16'),
             AQ: T.Tensor([B, H, NC, C, C], 'float16'),
             GLAST: T.Tensor([B, H, NC, K], 'float32'),
             INIT: T.Tensor([B, H, K, V], 'float32'),
             history: T.Tensor([B, H, NC, K, V], 'float16'),
             residual: T.Tensor([B, H, NC, C, V], 'float16'),
             WS: T.Tensor([NH, 2, C, V], 'float16'),
             UPD: T.Tensor([NH, 2, K, V], 'float16'),
             OS: T.Tensor([NH, C, V], 'float32'),
             final: T.Tensor([B, H, K, V], 'float32'),
             out: T.Tensor([B, H, S, V], 'float16')):
        with T.Kernel(NAIC, is_npu=True) as (bid, vid):
            my_h = NH // NAIC + T.if_then_else(bid < NH % NAIC, 1, 0)
            h_start = bid * (NH // NAIC) + T.min(bid, NH % NAIC)
            # ---- C-side buffers (single set; cross-step WAR via events) ----
            wl = T.alloc_L1([C, K], 'float16')
            kl = T.alloc_L1([C, K], 'float16')
            ql = T.alloc_L1([C, K], 'float16')
            al = T.alloc_L1([C, C], 'float16')
            sl = T.alloc_L1([K, V], 'float16')
            vl = T.alloc_L1([C, V], 'float16')
            wa = T.alloc_L0A([C, K], 'float16')
            qa = T.alloc_L0A([C, K], 'float16')
            ka1 = T.alloc_L0A([KH, C], 'float16')
            ka2 = T.alloc_L0A([KH, C], 'float16')
            aa = T.alloc_L0A([C, C], 'float16')
            ka_full = T.alloc_L0A([K, C], 'float16')
            wb = T.alloc_L0B([K, V], 'float16')
            kb = T.alloc_L0B([C, V], 'float16')
            qs = T.alloc_L0C([DEPTH,C,V],'float32')
            state_acc = T.alloc_L0C([K,V],'float32')
            # ---- V-side buffers (annotated overlay slots) ----
            live = T.alloc_ub([DEPTH, KH, V], 'float32')
            uf = T.alloc_ub([C // 2, V], 'float32')
            update = T.alloc_ub([KH, V], 'float32')
            wsf = T.alloc_ub([C // 2, V], 'float32')
            updateb = T.alloc_ub([KH, V], 'float16')
            ub = T.alloc_ub([C // 2, V], 'float16')
            typed = T.alloc_ub([KH, V], 'float16')
            wsb = T.alloc_ub([C // 2, V], 'float16')
            gate_row = T.alloc_ub([KH], 'float32')
            T.annotate_address({
                qs: 0, state_acc: 0,
                wa: 0, qa: 16384, ka1: 32768, ka2: 40960,
                ka_full: 32768, aa: 49152,
                live: LV_, uf: T1_,
                update: T1_, wsf: T2_, updateb: T3_,
                ub: T3_, typed: T3_, wsb: T4_,
                gate_row: GATE_,
            })
            with T.Scope('C'):
                for c in T.serial(NC):
                    for s in T.unroll(DEPTH):
                        hh = h_start + s
                        hb = hh // H
                        hh2 = hh % H
                        slot = c % 2
                        if s < my_h:
                            c_predict(c,s,HI,C,K,V)
                    for s in T.unroll(DEPTH):
                        hh=h_start+s
                        hb=hh//H
                        hh2=hh%H
                        slot=c%2
                        if s<my_h:
                            c_finish(c,s,HI,C,K,V,KH,TAIL_LAST,DEPTH)
            with T.Scope('V'):
                for c in T.serial(NC):
                    for s in T.unroll(DEPTH):
                        hh = h_start + s
                        hb = hh // H
                        hh2 = hh % H
                        slot = c % 2
                        if s < my_h:
                            if HI:
                                if c == 0:
                                    v_hist0(s, K, V, KH)
                            v_residual(c,s,HI,C,V)
                    for s in T.unroll(DEPTH):
                        hh=h_start+s
                        hb=hh//H
                        hh2=hh%H
                        slot=c%2
                        if s<my_h:
                            v_update(c,s,HI,SF,NC,C,K,V,KH,TAIL_LAST,S)
    return main
