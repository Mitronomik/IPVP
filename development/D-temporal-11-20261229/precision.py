"""Recreate float32 selection from NumPy-rebuilt inputs, preserving original batch shape."""
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
import audit11 as audit


def check(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = 0
    for seed in audit.SEEDS:
        weights = audit.a4.data(audit.TEN/'results'/f'weights_{seed-10100}.npz')
        def forward(x):
            for j in ('0','2','4'):
                x = F.linear(x,torch.from_numpy(weights[j+'.weight']),torch.from_numpy(weights[j+'.bias']))
                if j!='4':
                    x = torch.tanh(x)
            return x
        for block in (seed,seed+20000):
            events = audit.a4.data(folder/f'events_{block}.npz')
            i,t = np.where(events['buy'])
            ix = np.argsort(t,kind='stable')
            role = events['start'][i]
            sensor = events['confidence'][i,t]<.75
            modes = (role,role^(t>=events['S'][i]))
            inputs,choices = [],[]
            for w in range(3):
                for m,r in enumerate(modes):
                    act = events['action'][w,m,0,i,t]
                    tip = np.where(act==r,events['A'][w,i,t],events['B'][w,i,t])
                    z = np.where(sensor==(act==0),1,-1)*np.where(events['phase'][i,t]==tip,1,-3)
                    x,_ = audit.a10.windows(z,i,events['coin'][i,t])
                    inputs.append(x[ix].reshape(192,32,14))
                    choices.append(events['width'][w,m,i,t][ix].reshape(192,32))
            batch = torch.from_numpy(np.stack(inputs,axis=1).reshape(192,192,14).astype('float32'))
            labels = np.stack(choices,axis=1).reshape(192,192)
            for k,features in enumerate(batch):
                scores = forward(torch.cat([features,-features])).numpy()
                joint = .5*(scores[:192]+scores[192:])
                actual = np.array([4,12,32])[joint.argmax(1)]
                audit.equal(labels[k],actual)
                if block==911101 and k==56:
                    pos = np.flatnonzero(i[ix].reshape(192,32)[k]==23).item()
                    for m in (0,1):
                        index = pos+(2+m)*32
                        print('Seed',block,'weak',audit.M[m],'row 23 step 56 logits',joint[index].tolist(),
                              'selected',actual[index])
                rows += len(actual)
    print(rows,'length decisions exactly reproduced in float32')


if __name__=='__main__':
    check(Path(sys.argv[1]))
