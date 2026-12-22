from overdrive.config import LazyCall as L
from overdrive.solver import CompositeParamScheduler
from overdrive.solver import ConstantParamScheduler
from overdrive.solver import CosineParamScheduler
from overdrive.solver import LinearParamScheduler

lr_multiplier_100e = L(CompositeParamScheduler)(
    schedulers=[
        L(LinearParamScheduler)(
            start_value=1e-5,
            end_value=1.0,
            begin=0,
            end=500,
            by="iteration",
        ),
        L(ConstantParamScheduler)(
            value=1.0,
            begin=(500, "iteration"),
            end=50,
            by="epoch",
        ),
        L(CosineParamScheduler)(
            start_value=1.0,
            end_value=0.05,
            begin=50,
            end=100,
            by="epoch",
        ),
    ],
)
