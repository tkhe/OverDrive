from overdrive.config import LazyCall as L
from overdrive.solver import PolynomialDecayParamScheduler

lr_multiplier_160k = L(PolynomialDecayParamScheduler)(
    base_value=1.0,
    power=0.9,
    begin=0,
    end=160000,
    by="iteration",
)
