"""Refit the ten-state model under alternative times to active TB progression."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "TB_HIV_Ten_State"))

from progression_delay import run
from study_inputs import STUDY_INPUTS, study_inputs_for_scenario


def main():
    inputs = study_inputs_for_scenario(STUDY_INPUTS.relative_tb_risk)
    delays = (0., 22., 365.25 / inputs.joint_tb_start)
    results, _ = run(means=(0., 1.), methods=("NB", "PLE"), inputs=inputs, care_delays=delays)
    results["scenario"] = "Primary initialization"
    results["initial_recovered_tb"] = inputs.recovered_tb_0
    results["mean_general_treatment_start_days"] = 365.25 / inputs.tb_start
    results["mean_joint_treatment_start_days"] = 365.25 / inputs.joint_tb_start
    results.to_csv(HERE / "progression_times.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
