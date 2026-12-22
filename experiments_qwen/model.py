import importlib.metadata
import time
from pathlib import Path
import numpy as np
from .io import save, load


def download(cfg,root):
    from huggingface_hub import HfApi, snapshot_download
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    target=root/'model_source.json'
    info=load(target) if target.exists() else dict(model=cfg['model'],revision=HfApi().model_info(cfg['model'],revision=cfg['revision']).sha)
    save(target,info)
    path=snapshot_download(info['model'],revision=info['revision'],cache_dir=str(root/'hub'),
        allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.model','*.tiktoken'],max_workers=4)
    info['path']=path; save(target,info); return info


class Model:
    def __init__(self,cfg,source):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText
        self.torch=torch; self.cfg=cfg
        torch.set_num_threads(4)
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; no automatic CPU/model fallback')
        self.tokenizer=AutoTokenizer.from_pretrained(source['path'],local_files_only=True)
        # Qwen3.5 is packaged as conditional generation; request the text-only
        # class if supported, otherwise the official multimodal loader handles text.
        from transformers import AutoConfig
        config=AutoConfig.from_pretrained(source['path'],local_files_only=True)
        kwargs=dict(dtype=torch.bfloat16,device_map={'':'cuda'},local_files_only=True)
        self.model=AutoModelForImageTextToText.from_pretrained(source['path'],**kwargs).eval()
        self.vocab=int(config.text_config.vocab_size)
        self.valid=np.zeros(self.vocab,bool)
        for idx in self.tokenizer.get_vocab().values():
            if idx<self.vocab:self.valid[idx]=True
        blocked=set(self.tokenizer.all_special_ids)
        eos=self.model.generation_config.eos_token_id
        blocked.update(eos if isinstance(eos,list) else [eos] if eos is not None else [])
        for idx in blocked:
            if 0<=idx<self.vocab:self.valid[idx]=False
        self.blocked=np.flatnonzero(~self.valid).tolist()
        self.mask=torch.tensor(~self.valid,device='cuda')
        self.manifest=dict(model=source,device=torch.cuda.get_device_name(),dtype='bfloat16',
            probability_dtype='float64',vocab=self.vocab,blocked_token_ids=self.blocked,
            chat_template=self.tokenizer.chat_template,
            dependencies={p:importlib.metadata.version(p) for p in ('torch','transformers','numpy','scipy','accelerate')})

    def prompt(self,text):
        return self.tokenizer.apply_chat_template([{'role':'user','content':text}],
            tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)

    def probabilities(self,ids,past=None):
        torch=self.torch
        with torch.inference_mode():
            result=self.model(input_ids=torch.tensor([ids],device='cuda'),past_key_values=past,
                              use_cache=True,logits_to_keep=1)
            logits=result.logits[0,-1].float()/self.cfg['temperature']
            if len(logits)!=self.vocab:raise ValueError('Logits/tokenizer vocabulary mismatch')
            logits=logits.masked_fill(self.mask,float('-inf'))
            p=torch.softmax(logits,dim=-1).double().cpu().numpy()
        p/=p.sum()
        return p,result.past_key_values

    def generate(self,prompt,algorithm,condition,rng,bank_stride=None):
        from .algorithms import kl
        history=self.prompt(prompt); prompt_ids=history.copy(); output=[]; diagnostics=[]; bank=[]
        past=None; started=time.monotonic()
        seen=set()
        for t in range(self.cfg['tokens']):
            p,past=self.probabilities(history if past is None else [output[-1]],past)
            context=tuple(history[-algorithm.wm.context_width:]); repeated=context in seen; seen.add(context)
            begin=time.monotonic()
            # textGrain family and MCMark suppress repeated keyed contexts.
            masked=repeated and condition['family'] in ('textgrain','mcmark')
            q,d=algorithm.transform(p,history,{'kind':'control'} if masked else condition)
            transform_seconds=time.monotonic()-begin
            if not np.all(np.isfinite(q)) or np.any(q<0) or not np.isclose(q.sum(),1):raise ArithmeticError('Invalid Q')
            k=kl(q,p)
            if not np.isfinite(k) or k < -1e-9:raise ArithmeticError('Invalid KL')
            w=int(rng.choice(len(q),p=q))
            diagnostics.append(dict(position=t,token=w,token_kl=max(0.,k),base_entropy=float(-np.sum(p[p>0]*np.log(p[p>0]))),
                transform_seconds=transform_seconds,repeated_context_masked=masked,**d))
            if bank_stride and t%bank_stride==0:bank.append((p.copy(),history[-algorithm.wm.context_width:].copy()))
            output.append(w); history.append(w)
        self.torch.cuda.synchronize()
        text=self.tokenizer.decode(output,skip_special_tokens=True)
        return dict(text=text,tokens=output,prompt_tokens=prompt_ids,
            retokenized=self.tokenizer.encode(text,add_special_tokens=False),diagnostics=diagnostics,
            seconds=time.monotonic()-started,peak_gpu_bytes=self.torch.cuda.max_memory_allocated()),bank
