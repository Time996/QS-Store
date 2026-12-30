"""Multi-scale, market-conditioned network with explicit training and information ablations."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .contextual import CONDITIONS
from .forecast import EPOCHS, equal_clock
from .perception import N_PATH, WIDTH, TAPE, EVENT, PATCHES, CHANNELS, MISSING, STEPS
from .ranks import TECHNICAL

VARIANTS=("full","single","short","no_tape","no_events","no_context")
HEADS=("rank5","rank20","relative","tail")
INPUTS=WIDTH+len(TECHNICAL)+CONDITIONS
EXPERTS=4
BATCH=4096


def unpack(x,variant):
    if variant not in VARIANTS or x.ndim!=2 or x.shape[1]!=INPUTS:
        raise ValueError("Unknown treatment or input layout")
    a=x.float()/127.
    observed=x!=MISSING
    a=torch.where(observed,a,0.)
    b=WIDTH+len(TECHNICAL)
    path=a[:,:N_PATH].reshape(-1,len(STEPS),PATCHES,len(CHANNELS))
    valid=observed[:,:N_PATH:len(CHANNELS)].reshape(-1,len(STEPS),PATCHES,1)
    path=torch.cat([path,valid.float()],dim=3)
    # Scaling the extra inputs to zero keeps the parameter count and initialization identical.
    if variant=="short":
        path[:,2:]=0.
    tape=a[:,N_PATH:N_PATH+len(TAPE)]
    event=a[:,WIDTH-len(EVENT):WIDTH]
    core=a[:,WIDTH:b]
    context=a[:,b:]
    if variant=="no_tape":
        tape=torch.zeros_like(tape)
    if variant=="no_events":
        event=torch.zeros_like(event)
    if variant=="no_context":
        context=torch.zeros_like(context)
    return path.flatten(2),torch.cat([core,tape,event],dim=1),context


class Residual(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.hidden=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.SiLU(),
                                  nn.Dropout(.12),nn.Linear(width,width))

    def forward(self,x):
        return x+.5*self.hidden(x)


class DecisionNet(nn.Module):
    """Encode six ordered patches per scale, then combine conditional scale and task experts."""
    def __init__(self):
        super().__init__()
        self.history=nn.Sequential(nn.Linear((len(CHANNELS)+1)*PATCHES,24),nn.SiLU(),
                                   nn.Linear(24,16),nn.SiLU())
        self.condition=nn.Sequential(nn.Linear(CONDITIONS,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU())
        self.local=nn.Sequential(nn.Linear(len(TECHNICAL)+len(TAPE)+len(EVENT),48),nn.SiLU(),
                                 nn.Dropout(.10),nn.Linear(48,32),nn.SiLU())
        self.market_gate=nn.Linear(16,32)
        self.scales=nn.Sequential(nn.Linear(48,16),nn.SiLU(),nn.Linear(16,len(STEPS)))
        self.trunk=nn.Sequential(nn.Linear(48+len(STEPS)*16,64),nn.SiLU(),
                                 Residual(64),Residual(64),nn.LayerNorm(64))
        self.router=nn.Sequential(nn.Linear(64+16,16),nn.SiLU(),nn.Linear(16,EXPERTS))
        self.hidden=nn.Linear(64,EXPERTS*16)
        self.output=nn.Parameter(torch.empty(EXPERTS,16,len(HEADS)))
        self.bias=nn.Parameter(torch.tensor([0.,0.,0.,-1.]))
        nn.init.normal_(self.output,std=.06)

    def forward(self,x,variant="full"):
        path,stock,context=unpack(x,variant)
        regime=self.condition(context)
        local=self.local(stock)*(.5+torch.sigmoid(self.market_gate(regime)))
        state=torch.cat((local,regime),dim=1)
        scales=self.scales(state).softmax(dim=1)
        temporal=self.history(path)*scales.unsqueeze(-1)*len(STEPS)
        representation=self.trunk(torch.cat((state,temporal.flatten(1)),dim=1))
        prob=self.router(torch.cat((representation,regime),dim=1)).softmax(dim=1)
        hidden=F.silu(self.hidden(representation)).reshape(-1,EXPERTS,16)
        forecasts=torch.bmm(hidden.transpose(0,1).contiguous(),self.output).transpose(0,1)
        pred=(forecasts*prob.unsqueeze(-1)).sum(dim=1)+self.bias
        return pred,scales,prob


def objective(out,y,weight,variant):
    pred,_,gate=out
    main=(pred[:,1]-y[:,1]).square()
    if variant!="single":
        auxiliary=(.3*(pred[:,0]-y[:,0]).square()
                   +.3*F.smooth_l1_loss(pred[:,2],y[:,2],reduction="none")
                   +.1*F.binary_cross_entropy_with_logits(pred[:,3],y[:,3],reduction="none"))
        main=main+auxiliary
    diversity=.002*((gate.mean(dim=0)*EXPERTS-1)**2).mean()
    return (weight*main).mean()+diversity


def train(x,y,t,seed,variant,epochs=EPOCHS):
    if (len(t)!=len(x) or y.shape!=(len(t),4) or not np.isfinite(y).all()
            or variant not in VARIANTS or epochs<1 or x.dtype!=np.int8):
        raise ValueError("Bad training observations or treatment")
    torch.manual_seed(seed)
    model=DecisionNet()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.03)
    a,b=torch.from_numpy(x),torch.from_numpy(y)
    weight=torch.from_numpy((equal_clock(t)*len(t)).astype("float32"))
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(t)).split(BATCH):
            out=model(a[batch],variant)
            loss=objective(out,b[batch],weight[batch],variant)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite conditional loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    return model.eval()


@torch.no_grad()
def forecast(model,x,variant):
    outputs=[]
    for i in range(0,len(x),BATCH):
        pred,scales,gate=model(torch.from_numpy(x[i:i+BATCH]),variant)
        if variant=="single":
            # Only the second head is trained.
            pred=pred[:,1:2]
        else:
            pred[:,3]=pred[:,3].sigmoid()
        outputs.append(torch.cat([pred,scales,gate],dim=1).numpy())
    result=np.vstack(outputs)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite predictions")
    return result
