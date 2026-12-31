from overdrive.config import LazyCall as L
from overdrive.solver import PolynomialDecayParamScheduler
from overdrive.solver import WarmupParamScheduler

lr_multiplier_160k = L(WarmupParamScheduler)(
    scheduler=L(PolynomialDecayParamScheduler)(
        base_value=1.0,
        power=1.0,
        begin=1500,
        end=160000,
        by="iteration",
    ),
    warmup_length=1500,
    warmup_by="iteration",
    warmup_factor=1e-6,
    warmup_method="linear",
)
