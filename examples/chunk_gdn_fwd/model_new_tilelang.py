"""Fused GDN with the q/k/v/g/beta interface and BHSD layout of opt_gdn."""

import torch
from torch import nn

if __package__:
    from .gdn.fuse import fuse
    from .gdn.epilogue import epilogue
else:
    from gdn.fuse import fuse
    from gdn.epilogue import epilogue


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._constants = {}

    def forward(self, q, k, v, g, beta):
        if q.ndim != 4:
            raise ValueError("q must have shape [B,H,S,K]")
        B, H, S, K = q.shape
        if min(B, H, S) <= 0 or S % 64 or K != 128:
            raise NotImplementedError(
                "requires nonempty full 64-token chunks and K=128"
            )
        if k.shape != q.shape or v.shape != (B, H, S, 128):
            raise ValueError("k must match q; v must have shape [B,H,S,128]")
        if g.shape != (B, H, S) or beta.shape != (B, H, S):
            raise ValueError("GDN requires scalar g and beta with shape [B,H,S]")
        if (
            any(x.dtype != torch.float16 for x in (q, k, v, beta))
            or g.dtype != torch.float32
        ):
            raise ValueError("q/k/v/beta must be FP16 and g must be FP32")
        if any(
            x.device != q.device or not x.is_contiguous() for x in (q, k, v, g, beta)
        ):
            raise ValueError("all inputs must be contiguous and on the same device")
        V, C, NC, NT = 128, 64, S // 64, B * H * (S // 64)
        dev = q.device

        def empty(*shape, dt=torch.float16):
            return torch.empty(shape, device=dev, dtype=dt)

        if dev not in self._constants:
            eye = torch.stack([torch.eye(32, device=dev, dtype=torch.float32)] * 2)
            lower = torch.tril(torch.ones(C, C, device=dev, dtype=torch.float32))
            strict = torch.tril(torch.ones_like(lower), diagonal=-1)
            offsets = torch.tensor(
                [(j * 1024 + i * 32) * 4 for j in range(4) for i in range(32)],
                device=dev,
                dtype=torch.uint32,
            )
            scan_offsets = torch.tensor(
                [
                    [
                        (i - (1 << step) if i >= (1 << step) else 64) * 4
                        for i in range(64)
                    ]
                    for step in range(6)
                ],
                device=dev,
                dtype=torch.uint32,
            )
            self._constants[dev] = (
                lower,
                strict,
                eye,
                offsets,
                scan_offsets,
                empty(1, dt=torch.float32),
            )
        MI, MS, EYE, OFFSETS, SCAN_OFFSETS, INIT = self._constants[dev]
        GSUM = empty(B, H, NC, C, dt=torch.float32)
        GLAST = empty(B, H, NC, K, dt=torch.float32)
        KGN, QG = [empty(B, H, NC, C, K) for _ in range(2)]
        SEED = empty(NT, C, K + V)
        SQ, SK = [empty(NT, C, C, dt=torch.float32) for _ in range(2)]
        AQ = empty(NT, C, C)
        D = empty(NT, C, C, dt=torch.float32)
        A10, TMP = [empty(NT, 32, 32, dt=torch.float32) for _ in range(2)]
        IB, W, U = empty(NT, C, C), empty(NT, C, K), empty(NT, C, V)
        history, residual = empty(B, H, NC, K, V), empty(B, H, NC, C, V)
        WS, UPD = empty(B * H, 2, C, V), empty(B * H, 2, K, V)
        OS = empty(B * H, C, V, dt=torch.float32)
        final = empty(B, H, K, V, dt=torch.float32)
        output = empty(B, H, S, V)
        fuse(B, S, H, K, V)(
            q,
            k,
            v,
            g,
            beta,
            MI,
            MS,
            EYE,
            OFFSETS,
            SCAN_OFFSETS,
            GSUM,
            GLAST,
            KGN,
            QG,
            SEED,
            SQ,
            SK,
            AQ,
            D,
            A10,
            TMP,
            IB,
            W,
            U,
        )
        epilogue(B, S, H, K, V, 0, 0, max(min(20, B * H), (B * H + 3) // 4))(
            W.reshape(B, H, NC, C, K),
            U.reshape(B, H, NC, C, V),
            KGN,
            QG,
            AQ.reshape(B, H, NC, C, C),
            GLAST,
            INIT,
            history,
            residual,
            WS,
            UPD,
            OS,
            final,
            output,
        )
        return output
