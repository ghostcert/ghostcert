import argparse
import argparse
import yaml
import os
import random
import torch 
import torch.nn as nn
import numpy as np
import timm 
import sys
import gc 
sys.path.append('./DensePure')
sys.path.append("./smoothing/code")

from runners.diffpure_guided_densepure import GuidedDiffusion


class pretrained_diffusion_classifer(nn.Module):
    
    def __init__(self,args,config, model_path):
        super().__init__()
        self.args, self.config = args, config
        self.classifier = timm.create_model('beit_large_patch16_512', checkpoint_path=model_path)
        # diffusion model
        self.runner = GuidedDiffusion(self.args, self.config, device=self.config.device, model_dir='models/DensePure/pretrained')
        self.tag = None
        self.classifier.eval().cuda()                                                  
            
    def clear_memory(self):
        gc.collect()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, 'memory_stats'):
            torch.cuda.memory_stats()
        if hasattr(torch.cuda, 'reset_peak_memory_stats'):
            torch.cuda.reset_peak_memory_stats()
            
    def reset_counter(self):
        self.counter = torch.zeros(1, dtype=torch.int, device=self.config.device)
        
    def diffusion_denoiser(self,x):
        # return self.runner.image_editing_sample((x - 0.5) * 2, bs_id=self.counter.item(), tag=self.tag, sigma=self.args.sigma)
        return self.runner.image_editing_sample_grad((x - 0.5) * 2, bs_id=self.counter.item(), tag=self.tag, sigma=self.args.sigma)
    
    # sample_id does nothing, use it just because the object "smooth" use it
    
    def predict_label(self,x,sample_id=None):
        with torch.no_grad():
            # 2x - 1 = (x - mean)/std where mean = 0.5 and std = 0.5
            x = torch.nn.functional.interpolate(x, size=(512, 512), mode='bicubic')
            outputs = self.classifier(x) # convert from [0,1] to [-1,1]
            _, predicted = outputs.max(1)
        
        return predicted
    
    def release_mem(self):
        
        print("*** Clearning memory FOR Diffusion+Classifier ***")
        del self.classifier
        del self.runner
        del self.tag
        del self.config
        del self.args
        del self.counter
        torch.cuda.empty_cache()
    
    def __call__(self,x,sample_id=None):
        # a. denoiser with diffusion
        # print('b4 diffusion:',x.requires_grad)
        x = self.diffusion_denoiser(x)

        # print('after diffusion:',x.requires_grad)    
        # b. resize / upscale
        x = torch.nn.functional.interpolate(x, size=(512, 512), mode='bicubic')
        
        # print('after interpolate:',x.requires_grad)    
        out = self.classifier(x) # convert from [0,1] to [-1,1]
        # print('after classifier:',out.requires_grad)    
        self.counter += 1
        torch.cuda.empty_cache()
        
        return out
    
