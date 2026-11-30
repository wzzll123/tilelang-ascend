"""Fused scalar-gate GDN preparation, inverse and WY transform.

Plain QK/KK products stay FP32 until Vector applies exp(G_i-G_j) and the
causal/beta masks. Independent chunks retain the C77 pair schedule and its
FP32 block inverse. Inputs are native B/H/S/D; no KDA channel gate is used.
"""
import tilelang
from tilelang import language as T
from .common import CONFIG, FLAGS, event

# explicit UB byte offsets (UB = 192 KiB on A2)
GM_, QM_, KM_, TMP_, AUX_ = 0, 32768, 65536, 98304, 131072      # gate/solve overlay bases
T0_ = 163840                                                    # gate fp16 [64,128]
VB_ = 180224                                                   # beta input
BETA2_ = 184832                                                 # fp32 [128] cross-phase
QU_, KU_, MI_, MS_ = 0, 16384, 49152, 65536                     # solve fp32 [64,64]
BROAD_, WHOLE_ = 32768, 81920
DIAG_, PROD_, BROAD2_ = 98304 + 16384, 131072, 147456           # solve fp32 [2,32,32]
AB_ = 163840                                                  # solve fp16 [64,64]
O21U_ = 180224                                                  # fp32 [32,32]
RED_, ROWC_ = 185344, 185856
EYE_ = 186368                                    # fp32 [64] / [64,1]


@tilelang.jit(out_idx=[], pass_configs=CONFIG, compile_flags=FLAGS,
              target='ascendc', platform='A2')
def fuse(B, S, H, K, V, NAIC=20):
    C = 64
    NC = (S + C - 1) // C
    NT = B * H * NC
    NAIC = min(NAIC, (NT + 3) // 4)
    KV = K + V
    WY_BLOCK = 256 if K == 128 and V == 128 else (128 if K % 128 == 0 and V % 128 == 0 else 64)
    NB = KV // WY_BLOCK
    KB = K // WY_BLOCK

    @T.macro(hygienic=False)
    def c_score(t, flag, NC, H, C, K):
        cs = t % NC
        hs = (t // NC) % H
        bs = t // (NC * H)
        event('MTE1', 'MTE2')
        T.copy(q[bs, hs, cs*C:(cs+1)*C, 0:K], qkl[0:C,0:K])
        T.copy(k[bs, hs, cs*C:(cs+1)*C, 0:K], qkl[C:2*C,0:K])
        T.copy(k[bs, hs, cs*C:(cs+1)*C, 0:K], kgl)
        event('MTE2', 'MTE1')
        event('M', 'MTE1')
        T.copy(qkl, qka)
        T.copy(kgl, kgb, transpose=True)
        event('MTE1', 'M')
        event('FIX', 'M')
        T.mma(qka, kgb, qkc, init=True)
        event('M', 'FIX')
        T.copy(qkc[0:C,0:C], SQ[t, 0:C, 0:C])
        T.copy(qkc_bottom[0:C,0:C], SK[t, 0:C, 0:C])
        T.set_cross_flag('FIX', flag)

    @T.macro(hygienic=False)
    def c_cross(t, first):
        if not first:
            event('MTE1', 'MTE2')
            event('FIX', 'MTE2')
        T.copy(A10[t, 0:32, 0:32], l10)
        T.copy(Dm[t, 0:32, 0:32], d00)
        T.copy(Dm[t, 32:64, 32:64], d11)
        event('MTE2', 'MTE1')
        T.copy(d11, aa)
        T.copy(l10, bbl)
        event('MTE1', 'M')
        if not first:
            event('FIX', 'M')
        T.mma(aa, bbl, cc, init=True)
        event('M', 'FIX')
        T.copy(cc, TMPm[t, 0:32, 0:32])
        event('FIX', 'MTE2')
        T.copy(TMPm[t, 0:32, 0:32], temp)
        event('MTE2', 'MTE1')
        event('M', 'MTE1')
        T.copy(temp, aa)
        T.copy(d00, bbl)
        event('MTE1', 'M')
        event('FIX', 'M')
        T.mma(aa, bbl, cc, init=True)
        event('M', 'FIX')
        T.copy(cc,IB[t,32:64,0:32]) # FP32 cross directly converted to final FP16 block

    @T.macro(hygienic=False)
    def c_wy(t, first, NC, H, C, S, NB, KB, WY_BLOCK):
        event('FIX','MTE2') # final inverse cross block visible before IB load
        cw = t % NC
        hw = (t // NC) % H
        bw = t // (NC * H)
        full = cw * C + C <= S
        if not first:
            event('MTE1', 'MTE2')
        if WY_BLOCK == 256:
            T.copy(SEED[t,0:C,0:128],sl[0,0:C,0:128])
            if full:
                T.copy(v[bw,hw,cw*C:(cw+1)*C,0:128],sl[0,0:C,128:256])
            else:
                T.copy(SEED[t,0:C,128:256],sl[0,0:C,128:256])
        else:
            for n in T.serial(NB):
                if n < KB:
                    T.copy(SEED[t, 0:C, n * WY_BLOCK:(n + 1) * WY_BLOCK], sl[n, 0:C, 0:WY_BLOCK])
                elif full:
                    T.copy(v[bw, hw, cw * C:(cw + 1) * C, (n - KB) * WY_BLOCK:(n - KB + 1) * WY_BLOCK],
                           sl[n, 0:C, 0:WY_BLOCK])
                else:
                    T.copy(SEED[t, 0:C, n * WY_BLOCK:(n + 1) * WY_BLOCK], sl[n, 0:C, 0:WY_BLOCK])
        T.copy(IB[t, 0:C, 0:C], il)
        event('MTE2', 'MTE1')
        if not first:
            event('M', 'MTE1')
        T.copy(il, ia)
        for n in T.serial(NB):
            if n > 0:
                event('M', 'MTE1')
            T.copy(sl[n, 0:C, 0:WY_BLOCK], sb)
            event('MTE1', 'M')
            if n > 0:
                event('FIX', 'M')
            T.mma(ia, sb, acc, init=True)
            event('M', 'FIX')
            if WY_BLOCK == 256:
                T.copy(acc[0:C,0:128],W[t,0:C,0:128])
                T.copy(acc_right[0:C,0:128],U[t,0:C,0:128])
            else:
                if n < KB:
                    T.copy(acc, W[t, 0:C, n * WY_BLOCK:(n + 1) * WY_BLOCK])
                else:
                    T.copy(acc, U[t, 0:C, (n - KB) * WY_BLOCK:(n - KB + 1) * WY_BLOCK])
        event('MTE1', 'MTE2')
        event('M', 'MTE1')
        event('FIX', 'M')

    @T.macro(hygienic=False)
    def v_gate(t, ss, NC, H, C, K):
        c = t % NC
        h = (t // NC) % H
        b = t // (NC * H)
        event('V', 'MTE2')
        T.copy(g[b, h, c*C:(c+1)*C], g_rows)
        T.copy(q[b, h, c*C:(c+1)*C, 0:K], t0)
        T.copy(k[b, h, c*C:(c+1)*C, 0:K], gate_f16)
        T.copy(beta[b, h, c*C:(c+1)*C], beta_block)
        event('MTE2', 'V')
        T.tile.cast(qm, t0, 'CAST_NONE', C*K)
        T.tile.cast(km, gate_f16, 'CAST_NONE', C*K)
        T.tile.cast(beta2[ss*C:(ss+1)*C], beta_block, 'CAST_NONE', C)
        # Six inclusive-scan steps; the padded half stays zero for masked lanes.
        T.tile.fill(g_prefix, 0.0)
        T.pipe_barrier('V')
        T.copy(g_rows, g_prefix[0:C])
        T.pipe_barrier('V')
        for step in T.unroll(6):
            T.tile.gather(scan_tmp, g_prefix, scan_idx[step,0:C], 0)
            T.pipe_barrier('V')
            T.tile.add(g_prefix[0:C], g_prefix[0:C], scan_tmp)
            T.pipe_barrier('V')
        event('V', 'S')
        last_gate = T.alloc_var('float32', init=0.0)
        last_gate = g_prefix[C-1]
        event('S', 'V')
        T.tile.fill(exp_last_inv, last_gate)
        T.tile.fill(g_decay, last_gate)
        T.pipe_barrier('V')
        T.tile.sub(g_decay, g_decay, g_prefix[0:C])
        T.pipe_barrier('V')
        T.tile.exp(g_exp, g_prefix[0:C])
        T.tile.exp(g_decay, g_decay)
        T.pipe_barrier('V')
        event('V', 'MTE3')
        T.copy(g_prefix[0:C], GSUM[b,h,c,0:C])
        T.copy(exp_last_inv, GLAST[b,h,c,0:K])
        event('MTE3', 'V')
        event('V', 'S')
        T.tile.broadcast(gate_coeff, g_decay, axis=1)
        T.pipe_barrier('V')
        T.tile.mul(aux, km, gate_coeff)
        T.pipe_barrier('V')
        T.tile.cast(gate_f16, aux, 'CAST_RINT', C*K)
        event('V', 'MTE3')
        T.copy(gate_f16, KGN[b,h,c,0:C,0:K])
        event('MTE3', 'V')
        T.tile.broadcast(gate_coeff, g_exp, axis=1)
        T.pipe_barrier('V')
        T.tile.mul(aux, qm, gate_coeff)
        T.pipe_barrier('V')
        T.tile.cast(t0, aux, 'CAST_RINT', C*K)
        event('V', 'MTE3')
        T.copy(t0, QG[b,h,c,0:C,0:K])
        event('MTE3', 'V')
        T.tile.mul(aux, km, gate_coeff)
        T.pipe_barrier('V')
        T.tile.cast(t0, aux, 'CAST_RINT', C*K)
        event('V', 'MTE3')
        T.copy(t0, SEED[t,0:C,0:K])
        event('MTE3', 'V')

    @T.macro(hygienic=False)
    def v_mask_only(t, ss, C, q0):
        # mask phase for chunk t (betas reloaded from BT), then the decoupled
        # two-slab diagonal solve, then D/A10 stores
        c = t % NC
        if vid == 0:
            T.wait_cross_flag(2 + ss)       # score flag for slot vid*2+ss -> 2/3 or 4/5
        else:
            T.wait_cross_flag(4 + ss)
        event('V', 'MTE2')      # qu/beta2 free after the previous chunk's V reads
        event('MTE3', 'MTE2')   # pending AQ store drained before reloads
        T.copy(MI[0:64, 0:64], mi)   # NB: mi/ms alias gate-era UB (qm/km);
        T.copy(MS[0:64, 0:64], ms)   # they must be (re)loaded AFTER the gates.
        T.copy(SQ[t, 0:C, 0:C], qu)
        T.copy(SK[t, 0:C, 0:C], ku)
        c = t % NC
        h = (t // NC) % H
        b = t // (NC * H)
        T.copy(GSUM[b,h,c,0:C], g_score)
        event('MTE2', 'V')
        T.tile.broadcast(broad, g_score, axis=1)
        T.pipe_barrier('V')
        T.tile.broadcast(whole, g_score, axis=0)
        T.pipe_barrier('V')
        T.tile.sub(broad, broad, whole)
        T.pipe_barrier('V')
        # Zero the noncausal exponent before exp to avoid overflow.
        T.tile.mul(broad, broad, mi)
        T.pipe_barrier('V')
        T.tile.exp(broad, broad)
        T.pipe_barrier('V')
        T.tile.mul(qu, qu, broad)
        T.tile.mul(ku, ku, broad)
        T.pipe_barrier('V')
        T.tile.mul(qu, qu, mi)              # inclusive causal mask
        T.tile.broadcast(broad, beta2[ss * C:(ss + 1) * C], axis=1)
        T.tile.mul(ku, ku, broad)
        T.tile.mul(ku, ku, ms)
        T.tile.cast(ab, qu, 'CAST_RINT', C * C)
        event('V', 'MTE3')
        T.copy(ab, AQ[t, 0:C, 0:C])
        T._src_code('AscendC::PipeBarrier<PIPE_V>(); AscendC::SetMaskNorm(); AscendC::SetVectorMask<uint8_t>(uint64_t(0),uint64_t(0xffffffffULL)); AscendC::Muls<float,false>(o21[0],ku[2048],-1.0f,AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::UnaryRepeatParams(1,1,4,8)); AscendC::PipeBarrier<PIPE_V>();',o21.access_ptr('rw'),ku.access_ptr('r'))
        event('V','MTE3')
        T.copy(o21,A10[t,0:32,0:32])
        # diag slabs [L|R] for THIS chunk into the batched buffer
        if q0 == 0:
            T._src_code('AscendC::PipeBarrier<PIPE_V>(); AscendC::SetMaskNorm(); AscendC::SetVectorMask<uint8_t>(uint64_t(0),uint64_t(0xffffffffULL));\nAscendC::Muls<float,false>(diagAB[0],ku[0],1.0f,AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::UnaryRepeatParams(1,1,4,8));\nAscendC::Muls<float,false>(diagAB[1024],ku[2080],1.0f,AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::UnaryRepeatParams(1,1,4,8));\nAscendC::PipeBarrier<PIPE_V>();',diagAB.access_ptr('rw'),ku.access_ptr('r'))
        else:
            T._src_code('AscendC::PipeBarrier<PIPE_V>(); AscendC::SetMaskNorm(); AscendC::SetVectorMask<uint8_t>(uint64_t(0),uint64_t(0xffffffffULL));\nAscendC::Muls<float,false>(diagAB[2048],ku[0],1.0f,AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::UnaryRepeatParams(1,1,4,8));\nAscendC::Muls<float,false>(diagAB[3072],ku[2080],1.0f,AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::UnaryRepeatParams(1,1,4,8));\nAscendC::PipeBarrier<PIPE_V>();',diagAB.access_ptr('rw'),ku.access_ptr('r'))
        T.pipe_barrier('V')

    @T.macro(hygienic=False)
    def v_solve_store(t,C,q0):
        event('MTE3','V') # A10 o21 scratch drained; AQ and previous IB stores too.
        if q0 == 0:
            T._src_code('AscendC::PipeBarrier<PIPE_V>(); AscendC::SetMaskNorm(); AscendC::SetVectorMask<uint8_t>(uint64_t(0),uint64_t(0xffffffffULL)); AscendC::Mul<float,false>(prodAB[0],diagAB[0],beta2[0],AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::BinaryRepeatParams(1,1,1,4,4,0)); AscendC::PipeBarrier<PIPE_V>();',prodAB.access_ptr('rw'),diagAB.access_ptr('r'),beta2.access_ptr('r'))
        else:
            T._src_code('AscendC::PipeBarrier<PIPE_V>(); AscendC::SetMaskNorm(); AscendC::SetVectorMask<uint8_t>(uint64_t(0),uint64_t(0xffffffffULL)); AscendC::Mul<float,false>(prodAB[0],diagAB[2048],beta2[64],AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::BinaryRepeatParams(1,1,1,4,4,0)); AscendC::PipeBarrier<PIPE_V>();',prodAB.access_ptr('rw'),diagAB.access_ptr('r'),beta2.access_ptr('r'))
        event('V','MTE3')
        T.copy(prodAB[0,0:32,0:32],Dm[t,0:32,0:32]) # right cross operand D00*beta0
        T.copy(diagAB[q0+1,0:32,0:32],Dm[t,32:64,32:64]) # left D11 unscaled
        # All four IB quadrants initialized before cross starts; its lower block is overwritten by C.
        T.tile.fill(whole,0.)
        if q0 == 0:
            T._src_code('AscendC::PipeBarrier<PIPE_V>(); AscendC::SetMaskNorm(); AscendC::SetVectorMask<uint8_t>(uint64_t(0),uint64_t(0xffffffffULL)); AscendC::Muls<float,false>(whole[0],prodAB[0],1.0f,AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::UnaryRepeatParams(1,1,8,4)); AscendC::Mul<float,false>(whole[2080],diagAB[1024],beta2[32],AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::BinaryRepeatParams(1,1,1,8,4,0)); AscendC::PipeBarrier<PIPE_V>();',whole.access_ptr('rw'),prodAB.access_ptr('r'),diagAB.access_ptr('r'),beta2.access_ptr('r'))
        else:
            T._src_code('AscendC::PipeBarrier<PIPE_V>(); AscendC::SetMaskNorm(); AscendC::SetVectorMask<uint8_t>(uint64_t(0),uint64_t(0xffffffffULL)); AscendC::Muls<float,false>(whole[0],prodAB[0],1.0f,AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::UnaryRepeatParams(1,1,8,4)); AscendC::Mul<float,false>(whole[2080],diagAB[3072],beta2[96],AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::BinaryRepeatParams(1,1,1,8,4,0)); AscendC::PipeBarrier<PIPE_V>();',whole.access_ptr('rw'),prodAB.access_ptr('r'),diagAB.access_ptr('r'),beta2.access_ptr('r'))
        T.tile.cast(ibb,whole,'CAST_RINT',C*C)
        event('V','MTE3')
        T.copy(ibb,IB[t,0:C,0:C])
        event('MTE3','V') # completes DM and full IB before flag6/7 permits cross lower write.

    @T.prim_func
    def main(q: T.Tensor([B, H, S, K], 'float16'),
             k: T.Tensor([B, H, S, K], 'float16'),
             v: T.Tensor([B, H, S, V], 'float16'),
             g: T.Tensor([B, H, S], 'float32'),
             beta: T.Tensor([B, H, NC * C], 'float16'),
             MI: T.Tensor([64, 64], 'float32'),
             MS: T.Tensor([64, 64], 'float32'),
             EYE: T.Tensor([2,32,32], 'float32'),
             OFFSETS: T.Tensor([128], 'uint32'),
             SCAN_OFFSETS: T.Tensor([6,C], 'uint32'),
             GSUM: T.Tensor([B, H, NC, C], 'float32'),
             GLAST: T.Tensor([B, H, NC, K], 'float32'),
             KGN: T.Tensor([B, H, NC, C, K], 'float16'),
             QG: T.Tensor([B, H, NC, C, K], 'float16'),
             SEED: T.Tensor([NT, C, KV], 'float16'),
             SQ: T.Tensor([NT, C, C], 'float32'),
             SK: T.Tensor([NT, C, C], 'float32'),
             AQ: T.Tensor([NT, C, C], 'float16'),
             Dm: T.Tensor([NT, C, C], 'float32'),
             A10: T.Tensor([NT, 32, 32], 'float32'),
             TMPm: T.Tensor([NT, 32, 32], 'float32'),
             IB: T.Tensor([NT, C, C], 'float16'),
             W: T.Tensor([NT, C, K], 'float16'),
             U: T.Tensor([NT, C, V], 'float16')):
        NG = NT // 4 + (1 if NT % 4 else 0)
        with T.Kernel(NAIC, is_npu=True) as (bid, vid):
            my_tasks = NG // NAIC + T.if_then_else(bid < NG % NAIC, 1, 0)
            my_start = bid * (NG // NAIC) + T.min(bid, NG % NAIC)
            # ---- C-side buffers ----
            qkl = T.alloc_L1([2*C,K],'float16')
            kgl = T.alloc_L1([C, K], 'float16')
            qka = T.alloc_L0A([2*C,K],'float16')
            kgb = T.alloc_L0B([K, C], 'float16')
            qkc = T.alloc_L0C([2*C,C],'float32')
            qkc_bottom = T.alloc_L0C([2*C,C],'float32')
            l10 = T.alloc_L1([32, 32], 'float32')
            d00 = T.alloc_L1([32, 32], 'float32')
            d11 = T.alloc_L1([32, 32], 'float32')
            temp = T.alloc_L1([32, 32], 'float32')
            aa = T.alloc_L0A([32, 32], 'float32')
            bbl = T.alloc_L0B([32, 32], 'float32')
            cc = T.alloc_L0C([32, 32], 'float32')
            il = T.alloc_L1([C, C], 'float16')
            sl = T.alloc_L1([NB, C, WY_BLOCK], 'float16')
            ia = T.alloc_L0A([C, C], 'float16')
            sb = T.alloc_L0B([C, WY_BLOCK], 'float16')
            acc = T.alloc_L0C([C,WY_BLOCK],'float32')
            acc_right = T.alloc_L0C([C,WY_BLOCK],'float32')
            # ---- V-side buffers (annotated) ----
            g_rows = T.alloc_ub([C], 'float32')
            g_prefix = T.alloc_ub([2*C], 'float32')
            scan_tmp = T.alloc_ub([C], 'float32')
            scan_idx = T.alloc_ub([6,C], 'uint32')
            g_exp = T.alloc_ub([C], 'float32')
            g_decay = T.alloc_ub([C], 'float32')
            g_score = T.alloc_ub([C], 'float32')
            qm = T.alloc_ub([C, K], 'float32')
            km = T.alloc_ub([C, K], 'float32')
            aux = T.alloc_ub([C, K], 'float32')
            exp_last_inv = T.alloc_ub([K], 'float32')
            t0 = T.alloc_ub([C, K], 'float16')
            gate_f16 = T.alloc_ub([C,K], 'float16')
            gate_coeff = T.alloc_ub([C,K], 'float32')
            beta_block = T.alloc_ub([C], 'float16')
            beta2 = T.alloc_ub([2 * C], 'float32')
            qu = T.alloc_ub([C, C], 'float32')
            ku = T.alloc_ub([C, C], 'float32')
            mi = T.alloc_ub([C, C], 'float32')
            ms = T.alloc_ub([C, C], 'float32')
            broad = T.alloc_ub([C, C], 'float32')
            whole = T.alloc_ub([C, C], 'float32')
            ab = T.alloc_ub([C, C], 'float16')
            ibb = T.alloc_ub([C, C], 'float16')
            o21 = T.alloc_ub([32, 32], 'float32')
            originalL = T.alloc_ub([4,32,32],'float32')
            col_idx = T.alloc_ub([128],'uint32')
            rowcAB = T.alloc_ub([4 * 32], 'float32')
            eye = T.alloc_ub([2, 32, 32], 'float32')
            diagAB = T.alloc_ub([4, 32, 32], 'float32')   # chunks A/B slabs
            prodAB = T.alloc_ub([4, 32, 32], 'float32')
            broad2F = T.alloc_ub([4 * 32, 32], 'float32')   # flat alias view
            T.annotate_address({
                qkc: 65536, qkc_bottom: 69632, cc: 98304,
                acc: 0, acc_right: 32768, sb: 0,
                kgb: 32768, bbl: 49152, g_rows: GM_,
                g_prefix: GM_ + 256, g_exp: GM_ + 768, g_decay: GM_ + 1024,
                scan_tmp: GM_ + 1280, scan_idx: GM_ + 1536,
                g_score: TMP_, qm: QM_, km: KM_,
                aux: AUX_, gate_f16: TMP_, gate_coeff: TMP_, exp_last_inv: 184320,
                t0: T0_, beta2: BETA2_, beta_block: VB_,
                qu: QU_, ku: KU_, mi: MI_,
                ms: MS_, broad: BROAD_, whole: WHOLE_,
                ab: AB_, ibb: AB_, o21: O21U_,
                eye: EYE_, diagAB: DIAG_, prodAB: PROD_,
                rowcAB: ROWC_, originalL: QU_, col_idx: RED_,
                broad2F: BROAD2_,
            })
            with T.Scope('C'):
                T._src_code('AscendC::SetHF32Mode(AscendC::HF32Mode::DISABLE);')
                for gi in T.serial(my_tasks):
                    tb0 = 4 * (bid + gi * NAIC)
                    # --- score pair A (slots 0,2) then pair B (slots 1,3) ---
                    t = T.if_then_else((tb0 + 0) < NT, ((tb0 + 0) % (B*H)) * NC + (tb0 + 0) // (B*H), NT)
                    if t < NT:
                        c_score(t, 2, NC, H, C, K)
                    t = T.if_then_else((tb0 + 2) < NT, ((tb0 + 2) % (B*H)) * NC + (tb0 + 2) // (B*H), NT)
                    if t < NT:
                        c_score(t, 4, NC, H, C, K)
                    T.wait_cross_flag(0)
                    t = T.if_then_else((tb0 + 1) < NT, ((tb0 + 1) % (B*H)) * NC + (tb0 + 1) // (B*H), NT)
                    if t < NT:
                        c_score(t, 3, NC, H, C, K)
                    t = T.if_then_else((tb0 + 3) < NT, ((tb0 + 3) % (B*H)) * NC + (tb0 + 3) // (B*H), NT)
                    if t < NT:
                        c_score(t, 5, NC, H, C, K)
                    T.wait_cross_flag(1)
                    # --- cross pair A ---
                    T.wait_cross_flag(6)
                    t = T.if_then_else((tb0 + 0) < NT, ((tb0 + 0) % (B*H)) * NC + (tb0 + 0) // (B*H), NT)
                    if t < NT:
                        c_cross(t, True)
                    t = T.if_then_else((tb0 + 2) < NT, ((tb0 + 2) % (B*H)) * NC + (tb0 + 2) // (B*H), NT)
                    if t < NT:
                        c_cross(t, False)
                    # --- WY A, then cross B: no Vector finish roundtrip ---
                    t = T.if_then_else((tb0 + 0) < NT, ((tb0 + 0) % (B*H)) * NC + (tb0 + 0) // (B*H), NT)
                    if t < NT:
                        c_wy(t, True, NC, H, C, S, NB, KB, WY_BLOCK)
                    t = T.if_then_else((tb0 + 2) < NT, ((tb0 + 2) % (B*H)) * NC + (tb0 + 2) // (B*H), NT)
                    if t < NT:
                        c_wy(t, False, NC, H, C, S, NB, KB, WY_BLOCK)
                    # --- cross pair B ---
                    T.wait_cross_flag(7)
                    t = T.if_then_else((tb0 + 1) < NT, ((tb0 + 1) % (B*H)) * NC + (tb0 + 1) // (B*H), NT)
                    if t < NT:
                        c_cross(t, False)
                    t = T.if_then_else((tb0 + 3) < NT, ((tb0 + 3) % (B*H)) * NC + (tb0 + 3) // (B*H), NT)
                    if t < NT:
                        c_cross(t, False)
                    t = T.if_then_else((tb0 + 1) < NT, ((tb0 + 1) % (B*H)) * NC + (tb0 + 1) // (B*H), NT)
                    if t < NT:
                        c_wy(t, False, NC, H, C, S, NB, KB, WY_BLOCK)
                    t = T.if_then_else((tb0 + 3) < NT, ((tb0 + 3) % (B*H)) * NC + (tb0 + 3) // (B*H), NT)
                    if t < NT:
                        c_wy(t, False, NC, H, C, S, NB, KB, WY_BLOCK)
            with T.Scope('V'):
                T.copy(EYE[0, 0:32, 0:32], eye[0, 0:32, 0:32])
                T.copy(EYE[1, 0:32, 0:32], eye[1, 0:32, 0:32])
                T.copy(OFFSETS[0:128],col_idx)
                event('MTE2','V')
                for gi in T.serial(my_tasks):
                    event('V','MTE2')
                    event('MTE3','MTE2')
                    T.copy(SCAN_OFFSETS, scan_idx)
                    event('MTE2','V')
                    tA = T.if_then_else((4 * (bid + gi * NAIC) + 2 * vid) < NT, ((4 * (bid + gi * NAIC) + 2 * vid) % (B*H)) * NC + (4 * (bid + gi * NAIC) + 2 * vid) // (B*H), NT)
                    # gate pair A then B (flag set even for invalid slots)
                    if tA < NT:
                        v_gate(tA, 0, NC, H, C, K)
                    T.set_cross_flag('MTE3', 0)
                    tB = T.if_then_else((4 * (bid + gi * NAIC) + 2 * vid + 1) < NT, ((4 * (bid + gi * NAIC) + 2 * vid + 1) % (B*H)) * NC + (4 * (bid + gi * NAIC) + 2 * vid + 1) // (B*H), NT)
                    if tB < NT:
                        v_gate(tB, 1, NC, H, C, K)
                    T.set_cross_flag('MTE3', 1)
                # msA -> msB -> [oA wait] finA -> [oB wait] finB.
                    # diag/diagB are separate buffers, so chunk B's solve does not
                    # clobber chunk A's; C's cross(A) overlaps V's solve(B).
                    if tA < NT:
                        v_mask_only(tA, 0, C, 0)
                    # Immutable index metadata stays in a dedicated UB slot across tasks.
                    if tA < NT:
                        T._src_code('AscendC::PipeBarrier<PIPE_V>(); AscendC::SetMaskNorm(); AscendC::SetVectorMask<uint8_t>(uint64_t(0),uint64_t(0xffffffffffffffffULL));\nAscendC::Muls<float,false>(originalL[0],diagAB[0],1.0f,AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::UnaryRepeatParams());\nAscendC::PipeBarrier<PIPE_V>();\nAscendC::Muls<float,false>(diagAB[0],eye[0],1.0f,AscendC::MASK_PLACEHOLDER,uint8_t(16),AscendC::UnaryRepeatParams());\nAscendC::Muls<float,false>(diagAB[1024],eye[1024],1.0f,AscendC::MASK_PLACEHOLDER,uint8_t(16),AscendC::UnaryRepeatParams());\nAscendC::PipeBarrier<PIPE_V>();\nfor (int inv_col=0;inv_col<31;++inv_col) {\nAscendC::Gather<float>(rowcAB[0],originalL[0],col_idx[0],uint32_t(inv_col*4),uint32_t(64));\nAscendC::PipeBarrier<PIPE_V>();\nAscendC::Brcb<float>(broad2F[0],rowcAB[0],8,AscendC::BrcbRepeatParams(1,8));\nAscendC::PipeBarrier<PIPE_V>(); AscendC::SetMaskNorm(); AscendC::SetVectorMask<uint8_t>(uint64_t(0),uint64_t(0xffffffffULL));\nAscendC::Mul<float,false>(prodAB[0],diagAB[0+inv_col*32],broad2F[0],AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::BinaryRepeatParams(1,1,0,4,0,1));\nAscendC::Mul<float,false>(prodAB[1024],diagAB[1024+inv_col*32],broad2F[256],AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::BinaryRepeatParams(1,1,0,4,0,1));\nAscendC::PipeBarrier<PIPE_V>(); AscendC::SetMaskNorm(); AscendC::SetVectorMask<uint8_t>(uint64_t(0),uint64_t(0xffffffffffffffffULL));\nAscendC::Sub<float,false>(diagAB[0],diagAB[0],prodAB[0],AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::BinaryRepeatParams());\n}',originalL.access_ptr('rw'),diagAB.access_ptr('rw'),col_idx.access_ptr('r'),rowcAB.access_ptr('rw'),prodAB.access_ptr('rw'),broad2F.access_ptr('rw'),eye.access_ptr('r'))
                        v_solve_store(tA,C,0)
                    T.set_cross_flag('MTE3',6)
                    if tB < NT:
                        v_mask_only(tB, 1, C, 2)
                    if tB < NT:
                        T._src_code('AscendC::PipeBarrier<PIPE_V>(); AscendC::SetMaskNorm(); AscendC::SetVectorMask<uint8_t>(uint64_t(0),uint64_t(0xffffffffffffffffULL));\nAscendC::Muls<float,false>(originalL[0],diagAB[2048],1.0f,AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::UnaryRepeatParams());\nAscendC::PipeBarrier<PIPE_V>();\nAscendC::Muls<float,false>(diagAB[2048],eye[0],1.0f,AscendC::MASK_PLACEHOLDER,uint8_t(16),AscendC::UnaryRepeatParams());\nAscendC::Muls<float,false>(diagAB[3072],eye[1024],1.0f,AscendC::MASK_PLACEHOLDER,uint8_t(16),AscendC::UnaryRepeatParams());\nAscendC::PipeBarrier<PIPE_V>();\nfor (int inv_col=0;inv_col<31;++inv_col) {\nAscendC::Gather<float>(rowcAB[0],originalL[0],col_idx[0],uint32_t(inv_col*4),uint32_t(64));\nAscendC::PipeBarrier<PIPE_V>();\nAscendC::Brcb<float>(broad2F[0],rowcAB[0],8,AscendC::BrcbRepeatParams(1,8));\nAscendC::PipeBarrier<PIPE_V>(); AscendC::SetMaskNorm(); AscendC::SetVectorMask<uint8_t>(uint64_t(0),uint64_t(0xffffffffULL));\nAscendC::Mul<float,false>(prodAB[0],diagAB[2048+inv_col*32],broad2F[0],AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::BinaryRepeatParams(1,1,0,4,0,1));\nAscendC::Mul<float,false>(prodAB[1024],diagAB[3072+inv_col*32],broad2F[256],AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::BinaryRepeatParams(1,1,0,4,0,1));\nAscendC::PipeBarrier<PIPE_V>(); AscendC::SetMaskNorm(); AscendC::SetVectorMask<uint8_t>(uint64_t(0),uint64_t(0xffffffffffffffffULL));\nAscendC::Sub<float,false>(diagAB[2048],diagAB[2048],prodAB[0],AscendC::MASK_PLACEHOLDER,uint8_t(32),AscendC::BinaryRepeatParams());\n}',originalL.access_ptr('rw'),diagAB.access_ptr('rw'),col_idx.access_ptr('r'),rowcAB.access_ptr('rw'),prodAB.access_ptr('rw'),broad2F.access_ptr('rw'),eye.access_ptr('r'))
                        v_solve_store(tB,C,2)
                    T.set_cross_flag('MTE3',7)
    return main
