#make train
sbatch run_train.slurm
make evaluate
make evaluate SPLIT=train
make evaluate CHECKPOINT=results/last_model.pt SPLIT=train
./surrogate mygeo.vtk <velocity> <constriction_pct>