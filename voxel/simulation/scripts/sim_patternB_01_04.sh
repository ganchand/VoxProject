python ../run_perturbation.py --config ../configs/patternB_01_04.json

# Train the model with (pseudo PT + CN)
python ../run_training.py --config ../configs/sim_patternB_PT_04_07.json

# Train the model with (pseudo PT) only
python ../run_training.py --config ../../models/configs/configs/sim_patternB_PT_04_07.json


 