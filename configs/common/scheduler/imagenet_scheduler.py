from overdrive.config import LazyCall as L
from overdrive.solver.param_scheduler import MultiStepParamScheduler

lr_multiplier_100e = L(MultiStepParamScheduler)(
    values=[1.0, 0.1, 0.01, 0.001],
    milestones=[30, 60, 90],
    begin=0,
    end=100,
    by="epoch",
)
