import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.backends.cudnn.version())
print(torch.version.cuda)


"""
python dreamer.py  --configs panda_vision  --task panda_dense_v3 --logdir ./logdir/panda_v3 
pybullet==3.2.7
cvxopt==1.3.3
transforms3d==0.4.2
gymnasium==0.29.1
swanlab==0.7.15



"""