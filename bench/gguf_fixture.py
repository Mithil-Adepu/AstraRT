"""Write the seeded AstraRT GPT as a tied-embedding, FP32 GPT-2 GGUF."""

import gguf
import numpy as np


def export_gguf(model, path):
    writer = gguf.GGUFWriter(path, "gpt2")
    writer.add_name("AstraRT synthetic comparison")
    writer.add_tokenizer_model("none")
    writer.add_vocab_size(model.token.num_embeddings)
    writer.add_context_length(model.position.num_embeddings)
    writer.add_embedding_length(model.token.embedding_dim)
    writer.add_feed_forward_length(4 * model.token.embedding_dim)
    writer.add_head_count(model.heads)
    writer.add_block_count(len(model.blocks))
    writer.add_layer_norm_eps(model.final.eps)

    def add(name, module, bias=True):
        weight = module.weight.detach().numpy()
        writer.add_tensor(name + ".weight", weight)
        if bias:
            # llama.cpp requires explicit bias tensors for GPT-2 projections.
            b = module.bias
            writer.add_tensor(
                name + ".bias",
                (
                    b.detach().numpy()
                    if b is not None
                    else np.zeros(weight.shape[0], dtype=np.float32)
                ),
            )

    add("token_embd", model.token, False)
    add("position_embd", model.position, False)
    add("output_norm", model.final)
    for i, block in enumerate(model.blocks):
        for name, module in (
            ("attn_norm", block.ln1),
            ("attn_qkv", block.qkv),
            ("attn_output", block.proj),
            ("ffn_norm", block.ln2),
            ("ffn_up", block.up),
            ("ffn_down", block.down),
        ):
            add(f"blk.{i}.{name}", module)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
