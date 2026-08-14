python ../run_perturbation.py --config ../configs/patternA_blankgt.json

# Train the model with (pseudo PT + CN)
python ../../models/run_training.py --config ../../models/configs/sim_patternA.json

# Train the model with (pseudo PT) only
#python ../../models/run_training.py --config ../../models/configs/sim_patternA_PT.json


 