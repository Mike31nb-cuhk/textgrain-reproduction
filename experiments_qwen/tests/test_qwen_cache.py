"""Exercise the actual Qwen3.5 hybrid cache with small random weights, no download."""
import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration


def test_cached_next_token_matches_full_prefix():
    cfg=Qwen3_5Config(text_config=dict(vocab_size=32,hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
        layer_types=['linear_attention','full_attention'],full_attention_interval=2,
        linear_conv_kernel_dim=4,linear_key_head_dim=8,linear_value_head_dim=8,
        linear_num_key_heads=2,linear_num_value_heads=4,
        rope_parameters=dict(rope_type='default',rope_theta=10000,partial_rotary_factor=1.,mrope_section=[1,1,2])),
        vision_config=dict(depth=1,hidden_size=16,intermediate_size=32,num_heads=4,
            out_hidden_size=32,num_position_embeddings=16,patch_size=2,spatial_merge_size=2,
            temporal_patch_size=2,deepstack_visual_indexes=[]))
    torch.manual_seed(17)
    model=Qwen3_5ForConditionalGeneration(cfg).eval()
    ids=torch.tensor([[1,2,3,4,5]])
    with torch.inference_mode():
        full=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits
        prefix=model(input_ids=ids[:,:4],use_cache=True,logits_to_keep=1)
        cached=model(input_ids=ids[:,4:],past_key_values=prefix.past_key_values,use_cache=True,logits_to_keep=1).logits
    torch.testing.assert_close(cached,full,atol=1e-5,rtol=1e-5)
