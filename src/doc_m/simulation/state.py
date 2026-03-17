from enum import Enum, auto

class HealthState(Enum):
    NO_CVD_NO_DM = "No CVD, No Diabetes"
    NO_CVD_WITH_DM = "No CVD, With Diabetes"
    FIRST_STROKE = "First Stroke"
    FIRST_CHD_NO_RVSC = "First CHD w/o RVSC"
    FIRST_CHD_WITH_RVSC = "First CHD with RVSC"
    CVD_HIST_NO_DM = "CVD History, No Diabetes"
    CVD_HIST_WITH_DM = "CVD History, With Diabetes"
    SUBSEQUENT_STROKE = "Subsequent Stroke"
    SUBSEQUENT_CHD_NO_RVSC = "Subsequent CHD w/o RVSC"
    SUBSEQUENT_CHD_WITH_RVSC = "Subsequent CHD with RVSC"
    DM_DEATH = "DM_Death"
    STROKE_DEATH = "Stroke_Death"
    CHD_DEATH = "CHD_Death"
    NON_CMD_DEATH = "Non_DM_Non_CVD_Death"

DEATH_STATES = {
    HealthState.DM_DEATH,
    HealthState.STROKE_DEATH,
    HealthState.CHD_DEATH,
    HealthState.NON_CMD_DEATH
}

CVD_STATES = {
    HealthState.FIRST_STROKE,
    HealthState.FIRST_CHD_NO_RVSC,
    HealthState.FIRST_CHD_WITH_RVSC,
    HealthState.CVD_HIST_NO_DM,
    HealthState.CVD_HIST_WITH_DM,
    HealthState.SUBSEQUENT_STROKE,
    HealthState.SUBSEQUENT_CHD_NO_RVSC,
    HealthState.SUBSEQUENT_CHD_WITH_RVSC
}

DM_STATES = {
    HealthState.NO_CVD_WITH_DM,
    HealthState.CVD_HIST_WITH_DM
}
