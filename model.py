"""
Attention Is All You Need: Build the Transformer From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_token_to_id_vocab
def build_token_to_id_vocab(sentences, 
    specials=('<pad>', '<bos>', '<eos>', '<unk>')):
    mapping = {
        k: i for i, k in enumerate(specials)
    }
    i = len(specials)

    for s in sentences: 
        for c in s.split(' '):
            if c in mapping: continue
            else: 
                mapping[c] = i
                i += 1

    return mapping

# Step 2 - build_id_to_token_vocab
def build_id_to_token_vocab(token_to_id):

    return {v: k for k, v in token_to_id.items()}

# Step 3 - encode_sentence_to_ids
def encode_sentence_to_ids(sentence, token_to_id, unk_token='<unk>'):
    res = []
    for c in sentence.split(' '):
        if len(c) > 0:
            if c not in token_to_id: c = unk_token
            res.append(token_to_id.get(c))

    return res

# Step 4 - decode_ids_to_tokens
def decode_ids_to_tokens(ids, id_to_token):
    return [id_to_token[i] for i in ids]

# Step 5 - pad_id_sequence
def pad_id_sequence(ids, max_len, pad_id):
    return [i for i in ids + [pad_id for _ in range(max_len - len(ids))]][:max_len]

# Step 6 - stack_padded_sequences_to_batch
import torch

def stack_padded_sequences_to_batch(padded_sequences):
    """Stack a list of equal-length padded id sequences into a 2D LongTensor batch."""
    # TODO: stack padded id sequences into a (B, L) torch.long tensor
    return torch.tensor(padded_sequences,dtype = torch.long)

# Step 7 - scale_embeddings_by_sqrt_d_model
import math
import torch

def scale_embeddings_by_sqrt_d_model(embeddings, d_model):
    """Scale a token embedding tensor by sqrt(d_model)."""
    # TODO: rescale embeddings by sqrt(d_model) as in the original Transformer paper
    return embeddings * math.sqrt(d_model)

# Step 8 - compute_positional_div_term
import torch

def compute_positional_div_term(d_model):
    # TODO: return a 1D FloatTensor of length d_model // 2 holding the sinusoidal frequency divisors
    return torch.tensor([1e4**(-2*i/d_model) 
        for i in range(d_model // 2)],dtype = torch.float32)

# Step 9 - build_position_index_column
import torch

def build_position_index_column(max_len):
    """Return a (max_len, 1) float tensor of [0, 1, ..., max_len-1]."""
    # TODO: build a column vector of position indices from 0 to max_len-1
    return torch.tensor(list(range(max_len)),dtype = torch.float32).unsqueeze(1)

# Step 10 - fill_even_indices_with_sin
import torch

def fill_even_indices_with_sin(pe, position, div_term):
    """Fill even feature indices of pe with sin(position * div_term)."""

    pe[:, 0::2] = torch.sin(position * div_term)

    return pe

# Step 11 - fill_odd_indices_with_cos
import torch

def fill_odd_indices_with_cos(pe, position, div_term):

    pe[:, 1::2] = torch.cos(position * div_term)

    return pe

# Step 12 - build_sinusoidal_positional_encoding
import torch

def build_sinusoidal_positional_encoding(max_len, d_model):
    """Assemble the (max_len, d_model) sinusoidal positional encoding matrix."""
    # TODO: build the (max_len, d_model) sinusoidal positional encoding matrix
    pass
    pos = build_position_index_column(max_len)
    div = compute_positional_div_term(d_model)
    pe = torch.zeros(max_len, d_model)
    fill_even_indices_with_sin(pe, pos, div)
    fill_odd_indices_with_cos(pe, pos, div)

    return pe

# Step 13 - add_positional_encoding_to_embeddings
import torch

def add_positional_encoding_to_embeddings(embedded_batch, positional_encoding):
    # TODO: add the first L rows of positional_encoding to embedded_batch and return the sum.
    L = embedded_batch.shape[1]
    return embedded_batch + positional_encoding[:L].unsqueeze(0)

# Step 14 - build_padding_mask
import torch

def build_padding_mask(token_ids, pad_id):
    """Return a (B, 1, 1, L) bool mask: True where token_ids != pad_id."""
    # TODO: build a boolean mask marking non-pad positions, shaped for broadcasting against attention scores
    mask = token_ids != pad_id

    return mask.unsqueeze(1).unsqueeze(2)

# Step 15 - build_causal_mask
import torch

def build_causal_mask(seq_len):
    """Return a (1, 1, seq_len, seq_len) bool mask, True on and below diagonal."""
    # TODO: build a lower-triangular boolean causal mask of shape (1, 1, seq_len, seq_len)
    mask = torch.zeros((seq_len, seq_len)) == 1
    for j in range(seq_len):
        for i in range(j, seq_len):
            mask[i, j] = True

    return mask.unsqueeze(0).unsqueeze(1)

# Step 16 - combine_padding_and_causal_masks
import torch

def combine_padding_and_causal_masks(padding_mask, causal_mask):
    # TODO: combine a (B,1,1,L) padding mask with a (1,1,L,L) causal mask into (B,1,L,L).
    return padding_mask * causal_mask

# Step 17 - compute_raw_attention_scores
import torch

def compute_raw_attention_scores(query, key):
    """Compute raw attention scores Q @ K^T over the last two dimensions."""
    # TODO: matmul query with the transpose of key over the last two axes
    return query @ key.swapaxes(-1, -2)

# Step 18 - scale_attention_scores
import torch
import math

def scale_attention_scores(scores, d_k):
    # TODO: divide raw attention scores by sqrt(d_k) to stabilize softmax inputs
    return scores / math.sqrt(d_k)

# Step 19 - mask_attention_scores_with_neg_inf
import torch

def mask_attention_scores_with_neg_inf(scores, mask):
    """Set entries of scores where mask is False to -inf."""
    def expand_mask(mask, scores):
        while mask.ndim < scores.ndim:
            mask = mask.unsqueeze(1)

        return mask.expand_as(scores)

    scores = torch.where(~expand_mask(mask, scores), -torch.inf, scores)
    return scores

# Step 20 - softmax_attention_weights
import torch

def softmax_attention_weights(masked_scores):
    # TODO: softmax over the last axis, zeroing rows that are entirely -inf
    x = torch.exp(masked_scores - masked_scores.max(axis = -1, keepdims = True).values)
    x = torch.where(torch.isfinite(masked_scores), x, 0.0)
    return x / (x.sum(axis = -1, keepdims = True) + 1e-8)

# Step 21 - apply_attention_weights_to_values
import torch

def apply_attention_weights_to_values(attention_weights, value):
    """Multiply attention weights by the value matrix to produce context vectors."""
    # TODO: combine attention weights (..., Lq, Lk) with value (..., Lk, d_v)
    return attention_weights @ value

# Step 22 - scaled_dot_product_attention
import torch
import numpy as np

def scaled_dot_product_attention(query, key, value, mask=None):
    """Run scaled dot-product attention; return (context, attention_weights)."""
    # TODO: chain raw scores, scale by sqrt(d_k), optionally mask, softmax, then mix values

    d_k = query.shape[-1]
    scaled = query @ key.swapaxes(-2,-1) / np.sqrt(d_k)
    if mask is not None:
        scaled = mask_attention_scores_with_neg_inf(scaled, mask)

    weights = softmax_attention_weights(scaled)
    return weights @ value, weights

# Step 23 - split_last_dim_into_heads
import torch

def split_last_dim_into_heads(tensor, num_heads):
    # TODO: reshape (B, L, d_model) into (B, L, num_heads, d_model // num_heads)
    B, L = tensor.shape[0], tensor.shape[1]
    return tensor.reshape(B,L,num_heads,-1)

# Step 24 - transpose_heads_before_sequence
import torch

def transpose_heads_before_sequence(split_tensor):
    # TODO: rearrange (B, L, num_heads, d_k) into (B, num_heads, L, d_k).
    return split_tensor.swapaxes(1, 2)

# Step 25 - merge_heads_back_to_model_dim
import torch

def merge_heads_back_to_model_dim(multi_head_tensor):
    # TODO: merge the head axis back into the feature axis to reconstruct d_model
    B, n, L, d_k = multi_head_tensor.shape
    return multi_head_tensor.swapaxes(1, 2).reshape(B, L, -1)

# Step 26 - apply_linear_projection
def apply_linear_projection(x, weight, bias=None):
    # TODO: return x @ weight^T + bias (bias may be None) with shape (..., out_features)
    return x @ weight.T + (bias if bias is not None else 0)

# Step 27 - project_to_query_key_value
def project_to_query_key_value(x, w_q, b_q, w_k, b_k, w_v, b_v):
    # TODO: project x into separate query, key, and value tensors via three linear layers
    return (apply_linear_projection(x, w_q, b_q),
    apply_linear_projection(x, w_k, b_k),
    apply_linear_projection(x, w_v, b_v))

# Step 28 - split_qkv_into_heads
import torch

def split_qkv_into_heads(q, k, v, num_heads):
    # TODO: split each of q, k, v into (B, num_heads, L, d_k) and return as a tuple
    return (
        split_last_dim_into_heads(q, num_heads).swapaxes(1, 2),
        split_last_dim_into_heads(k, num_heads).swapaxes(1, 2),
        split_last_dim_into_heads(v, num_heads).swapaxes(1, 2)
    )

# Step 29 - multi_head_scaled_dot_product_attention
import torch

def multi_head_scaled_dot_product_attention(q_h, k_h, v_h, mask=None):
    # TODO: run scaled dot-product attention over per-head Q, K, V and return (context, weights)

    return scaled_dot_product_attention(q_h, k_h, v_h, mask)

# Step 30 - merge_heads_and_project_output
import torch

def merge_heads_and_project_output(context, w_o, b_o):
    # TODO: merge the head axis back into d_model and apply the output linear projection.

    return apply_linear_projection(
        merge_heads_back_to_model_dim(context), w_o, b_o)

# Step 31 - assemble_multi_head_attention_forward
def assemble_multi_head_attention_forward(query, key, value, w_q, w_k, w_v, w_o, num_heads, mask=None):
    # TODO: project Q/K/V, split into heads, run scaled dot-product attention, merge heads, output projection.

    Q, K, V = apply_linear_projection(query, w_q),apply_linear_projection(key, w_k),apply_linear_projection(value, w_v)
    Q, K, V = split_qkv_into_heads(Q, K, V, num_heads)
    context, attn_weights = scaled_dot_product_attention(Q, K, V, mask)

    return merge_heads_and_project_output(context, w_o, None)

# Step 32 - apply_ffn_first_linear_and_relu
import numpy as np

def apply_ffn_first_linear_and_relu(x, w1, b1):
    # TODO: project x by w1, add b1, then apply a ReLU activation.
    return np.maximum(0, x @ w1 + b1)

# Step 33 - apply_ffn_second_linear
import torch

def apply_ffn_second_linear(hidden, w2, b2):
    # TODO: project hidden (..., d_ff) back to (..., d_model) via w2 and b2.
    return hidden @ w2 + b2

# Step 34 - position_wise_feed_forward_network
import torch

def position_wise_feed_forward_network(x, w1, b1, w2, b2):
    # TODO: compose the two FFN linears with a ReLU in between, returning shape (B, T, d_model).
    return torch.maximum(torch.tensor(0), x @ w1 + b1) @ w2 + b2

# Step 35 - compute_layer_norm_mean_and_variance
import torch

def compute_layer_norm_mean_and_variance(x):
    # TODO: return (mean, variance) reduced over the last dim with shape (..., 1)
    return x.mean(axis = -1, keepdims = True), x.var(axis = -1,correction = 0, keepdims = True)

# Step 36 - normalize_and_scale_with_gamma_beta
import torch

def normalize_and_scale_with_gamma_beta(x, gamma, beta, eps=1e-5):
    # TODO: standardize x along the last axis then apply gamma and beta affine transform
    m, v = compute_layer_norm_mean_and_variance(x)
    return (x - m)/ torch.sqrt(v + eps) * gamma + beta

# Step 37 - apply_residual_add_and_norm
import torch

def apply_residual_add_and_norm(residual_input, sublayer_output, gamma, beta, eps=1e-5):
    # TODO: combine the residual with the sublayer output and layer-normalize the result.
    return normalize_and_scale_with_gamma_beta(residual_input + sublayer_output, gamma, beta, eps)

# Step 38 - apply_dropout_with_keep_mask
def apply_dropout_with_keep_mask(x, keep_mask, keep_prob):
    # TODO: multiply x by the boolean keep_mask and rescale by 1/keep_prob.
    return x * keep_mask * 1 / keep_prob

# Step 39 - encoder_layer_self_attention_sublayer
def encoder_layer_self_attention_sublayer(x, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    # TODO: run multi-head self-attention on x and wrap with residual add-and-norm.
    o = assemble_multi_head_attention_forward(x, x, x, w_q, w_k, w_v, w_o, num_heads, src_mask)
    return apply_residual_add_and_norm(x, o, gamma, beta)

# Step 40 - encoder_layer_feed_forward_sublayer
def encoder_layer_feed_forward_sublayer(x, w1, b1, w2, b2, gamma, beta):
    # TODO: run the position-wise FFN on x and wrap it with residual add-and-norm.

    o = position_wise_feed_forward_network(x, w1, b1, w2, b2)
    return apply_residual_add_and_norm(x, o, gamma, beta)

# Step 41 - assemble_encoder_layer
def assemble_encoder_layer(x, layer_params, num_heads, src_mask):
    # TODO: chain the self-attention sublayer and the feed-forward sublayer using layer_params.

    return encoder_layer_feed_forward_sublayer(
        encoder_layer_self_attention_sublayer(
            x, layer_params['w_q'],layer_params['w_k'],layer_params['w_v'],
            layer_params['w_o'],layer_params['attn_gamma'],layer_params['attn_beta'],
            num_heads, src_mask,
        ), layer_params['w1'],layer_params['b1'],layer_params['w2'],layer_params['b2'],
        layer_params['ffn_gamma'],layer_params['ffn_beta']
    )

# Step 42 - stack_encoder_layers
def stack_encoder_layers(x, encoder_layer_params_list, num_heads, src_mask):
    # TODO: sequentially apply each encoder layer to the running hidden state and return the final tensor.
    for params in encoder_layer_params_list:
        x = assemble_encoder_layer(
            x, params, num_heads, src_mask
        )
    return x

# Step 43 - decoder_layer_masked_self_attention_sublayer
import torch

def decoder_layer_masked_self_attention_sublayer(y, w_q, w_k, w_v, w_o, gamma, beta, num_heads, tgt_mask):
    # TODO: run masked multi-head self-attention on y and wrap with residual add-and-norm.
    return apply_residual_add_and_norm(y, 
        assemble_multi_head_attention_forward(
            y, y, y, w_q, w_k, w_v, w_o, num_heads, tgt_mask
        ),gamma, beta
    )

# Step 44 - decoder_layer_cross_attention_sublayer
import torch

def decoder_layer_cross_attention_sublayer(y, encoder_output, w_q, w_k, w_v, w_o, 
    gamma, beta, num_heads, src_mask):
    # TODO: run multi-head cross-attention (Q from y, K/V from encoder_output) and wrap with add-and-norm
    a = assemble_multi_head_attention_forward(
            y, encoder_output, encoder_output, 
            w_q, w_k, w_v, w_o, num_heads, src_mask
        )

    return apply_residual_add_and_norm(y, a, gamma, beta)

# Step 45 - decoder_layer_feed_forward_sublayer
import torch

def decoder_layer_feed_forward_sublayer(y, w1, b1, w2, b2, gamma, beta):
    # TODO: run the position-wise FFN on y and wrap it with residual add-and-norm
    o = position_wise_feed_forward_network(y, w1, b1, w2, b2)
    return apply_residual_add_and_norm(y, o, gamma, beta)

# Step 46 - assemble_decoder_layer
def assemble_decoder_layer(y, encoder_output, layer_params, num_heads, src_mask, tgt_mask):
    """Run a full decoder layer: masked self-attention, cross-attention, then FFN.

    layer_params keys (all torch tensors):
      masked self-attention : w_q_self, w_k_self, w_v_self, w_o_self, self_gamma, self_beta
      cross-attention       : w_q_cross, w_k_cross, w_v_cross, w_o_cross, cross_gamma, cross_beta
      feed-forward          : w1, b1, w2, b2, ffn_gamma, ffn_beta
    """
    # TODO: chain the three decoder sublayers using params from layer_params.
    o = decoder_layer_masked_self_attention_sublayer(
            y, layer_params['w_q_self'],layer_params['w_k_self'],layer_params['w_v_self'],
            layer_params['w_o_self'],layer_params['self_gamma'],layer_params['self_beta'],
            num_heads, tgt_mask,
        )

    c = decoder_layer_cross_attention_sublayer(
      o, encoder_output,layer_params['w_q_cross'],layer_params['w_k_cross'],layer_params['w_v_cross'],
            layer_params['w_o_cross'],layer_params['cross_gamma'],layer_params['cross_beta'], num_heads, src_mask
    )

    return decoder_layer_feed_forward_sublayer(
        c, layer_params['w1'],layer_params['b1'],layer_params['w2'],layer_params['b2'],
        layer_params['ffn_gamma'],layer_params['ffn_beta']
    )

# Step 47 - stack_decoder_layers
def stack_decoder_layers(y, encoder_output, decoder_layer_params_list, num_heads, src_mask, tgt_mask):
    # TODO: sequentially apply each decoder layer to the running target hidden state.
    for layer_params in decoder_layer_params_list:
        y = assemble_decoder_layer(
            y, encoder_output, layer_params, num_heads, src_mask, tgt_mask
        )

    return y

# Step 48 - apply_final_output_projection
def apply_final_output_projection(decoder_output, output_projection_weight, output_projection_bias=None):
    # TODO: project decoder hidden states (B, T, D) to vocabulary logits (B, T, V).
    return apply_linear_projection(
        decoder_output, output_projection_weight, output_projection_bias
    )

# Step 49 - tie_output_projection_to_token_embeddings
import torch

def tie_output_projection_to_token_embeddings(token_embedding_weight):
    """Return an output projection weight that shares storage with token_embedding_weight.

    Input shape: (vocab_size, d_model). Output shape: (d_model, vocab_size).
    """
    # TODO: return an output projection weight tied to the token embedding matrix
    return token_embedding_weight.T

# Step 50 - apply_log_softmax_over_vocab
def apply_log_softmax_over_vocab(logits):
    # TODO: Convert decoder logits (B, T, V) into log probabilities over the vocabulary axis.
    import torch
    return torch.log_softmax(logits,dim = -1)

# Step 51 - run_transformer_forward
def run_transformer_forward(src_ids, tgt_ids, model_params, num_heads, pad_id):
    src_embedding, tgt_embedding, encoder_layers, decoder_layers, output_projection = (
        model_params['src_embedding'],model_params['tgt_embedding'],
        model_params['encoder_layers'],model_params['decoder_layers'],
        model_params['output_projection']
    )
    d_model = src_embedding.shape[1]
    max_len = max(src_ids.shape[1], tgt_ids.shape[1])
    pos_encoding = build_sinusoidal_positional_encoding(max_len, d_model)

    x = scale_embeddings_by_sqrt_d_model(src_embedding[src_ids], d_model)
    x = add_positional_encoding_to_embeddings(x,pos_encoding)

    src_mask = build_padding_mask(src_ids, pad_id)
    tgt_mask = combine_padding_and_causal_masks(
        build_padding_mask(tgt_ids, pad_id),build_causal_mask(tgt_ids.shape[1]))

    encoder_out = stack_encoder_layers(x, encoder_layers, num_heads, src_mask)

    y = scale_embeddings_by_sqrt_d_model(tgt_embedding[tgt_ids], d_model)
    y = add_positional_encoding_to_embeddings(y, pos_encoding)
    
    out = stack_decoder_layers(y, encoder_out, decoder_layers, num_heads, src_mask, tgt_mask)
    logits = apply_final_output_projection(out, output_projection)
    return apply_log_softmax_over_vocab(logits)

# Step 52 - init_encoder_layer_parameters
import torch
import math
def init_encoder_layer_parameters(d_model, num_heads, d_ff):
    return {
        'w_q': torch.nn.Parameter(torch.randn(d_model, d_model) / math.sqrt(d_model)),
        'w_k': torch.nn.Parameter(torch.randn(d_model, d_model) / math.sqrt(d_model)),
        'w_v': torch.nn.Parameter(torch.randn(d_model, d_model) / math.sqrt(d_model)),
        'w_o': torch.nn.Parameter(torch.randn(d_model, d_model) / math.sqrt(d_model)),
        'w1': torch.nn.Parameter(torch.randn(d_model, d_ff) / math.sqrt(d_model)),
        'b1': torch.nn.Parameter(torch.zeros(d_ff)),
        'w2': torch.nn.Parameter(torch.randn(d_ff, d_model) / math.sqrt(d_ff)),
        'b2': torch.nn.Parameter(torch.zeros(d_model)),
        'attn_gamma': torch.nn.Parameter(torch.ones(d_model)),
        'attn_beta': torch.nn.Parameter(torch.zeros(d_model)),
        'ffn_gamma': torch.nn.Parameter(torch.ones(d_model)),
        'ffn_beta': torch.nn.Parameter(torch.zeros(d_model)),
    }

# Step 53 - init_decoder_layer_parameters
import torch

def init_decoder_layer_parameters(d_model, num_heads, d_ff):
    return {
        'w_q_self': torch.nn.Parameter(torch.randn(d_model, d_model) / math.sqrt(d_model)),
        'w_k_self': torch.nn.Parameter(torch.randn(d_model, d_model) / math.sqrt(d_model)),
        'w_v_self': torch.nn.Parameter(torch.randn(d_model, d_model) / math.sqrt(d_model)),
        'w_o_self': torch.nn.Parameter(torch.randn(d_model, d_model) / math.sqrt(d_model)),
        'w_q_cross': torch.nn.Parameter(torch.randn(d_model, d_model) / math.sqrt(d_model)),
        'w_k_cross': torch.nn.Parameter(torch.randn(d_model, d_model) / math.sqrt(d_model)),
        'w_v_cross': torch.nn.Parameter(torch.randn(d_model, d_model) / math.sqrt(d_model)),
        'w_o_cross': torch.nn.Parameter(torch.randn(d_model, d_model) / math.sqrt(d_model)),
        'w1': torch.nn.Parameter(torch.randn(d_model, d_ff) / math.sqrt(d_model)),
        'b1': torch.nn.Parameter(torch.zeros(d_ff)),
        'w2': torch.nn.Parameter(torch.randn(d_ff, d_model) / math.sqrt(d_ff)),
        'b2': torch.nn.Parameter(torch.zeros(d_model)),
        'self_gamma': torch.nn.Parameter(torch.ones(d_model)),
        'self_beta': torch.nn.Parameter(torch.zeros(d_model)),
        'cross_gamma': torch.nn.Parameter(torch.ones(d_model)),
        'cross_beta': torch.nn.Parameter(torch.zeros(d_model)),
        'ffn_gamma': torch.nn.Parameter(torch.ones(d_model)),
        'ffn_beta': torch.nn.Parameter(torch.zeros(d_model)),
    }

# Step 54 - init_embedding_and_projection_parameters
import torch

def rand_weights(dim1, dim2):
    return torch.nn.Parameter(torch.randn(dim1, dim2) / math.sqrt(dim1))

def init_embedding_and_projection_parameters(vocab_size, d_model, tie_weights=True):
    """Allocate src/tgt embeddings and output projection (optionally tied)."""
    # TODO: allocate three (vocab_size, d_model) tensors with requires_grad=True
    tgt_embedding = rand_weights(vocab_size, d_model)
    return {
        'src_embedding': rand_weights(vocab_size, d_model), 
        'tgt_embedding': tgt_embedding,
        'output_projection': tgt_embedding if tie_weights else rand_weights(vocab_size, d_model),
    }

# Step 55 - collect_model_parameters_into_list
import torch

from functools import reduce

def collect_model_parameters_into_list(encoder_layer_params, decoder_layer_params, embedding_params):
    # TODO: walk the encoder, decoder, and embedding dicts and return a flat deduped list of tensors
    res = {}
    for layer in encoder_layer_params:
        for v in layer.values():
            res[id(v)] = v

    for layer in decoder_layer_params:
        for v in layer.values():
            res[id(v)] = v

    for v in embedding_params.values():
        if id(v) not in res:
            res[id(v)] = v

    return list(res.values())

# Step 56 - shift_targets_right_with_start_token
def shift_targets_right_with_start_token(target_ids, start_token_id):
    # TODO: prepend start_token_id and drop the last column so output shape matches target_ids
    return torch.cat([torch.full((target_ids.size(0), 1), start_token_id), target_ids[:, :-1]], dim=1)

# Step 57 - compute_noam_learning_rate
import numpy as np
def compute_noam_learning_rate(step, d_model, warmup_steps):
    # TODO: return the Noam warmup learning rate for the given step.
    return d_model ** (-0.5) * min(step ** (-0.5), step * warmup_steps ** (-1.5))

# Step 58 - build_uniform_smoothing_distribution
import torch

def build_uniform_smoothing_distribution(shape, vocab_size, epsilon):
    # TODO: return a float tensor of `shape` filled with epsilon / (vocab_size - 2).
    return torch.full(shape, epsilon / (vocab_size - 2))

# Step 59 - set_confidence_on_gold_tokens
import torch

def set_confidence_on_gold_tokens(smoothed_distribution, gold_token_ids, confidence):
    """Place confidence mass at gold-token positions of a smoothed target distribution."""
    # tensor.scatter_(dim, index, src)
    new_smoothed = smoothed_distribution.clone()
    return new_smoothed.scatter_(
        dim=-1,
        index=gold_token_ids.unsqueeze(-1),
        value=confidence
    )

# Step 60 - zero_pad_column_and_pad_token_rows
import torch

def zero_pad_column_and_pad_token_rows(smoothed_distribution, gold_token_ids, pad_id):
    # TODO: zero the pad column and the rows where the gold token equals pad_id
    smoothed_distribution[..., pad_id] = 0
    smoothed_distribution[gold_token_ids == pad_id] = 0
    return smoothed_distribution

# Step 61 - compute_label_smoothed_kl_loss
import torch

def compute_label_smoothed_kl_loss(log_probabilities, smoothed_distribution):
    """Return the summed KL loss over all (batch, time, vocab) entries."""
    # TODO: combine log_probabilities with the smoothed target distribution into a scalar loss
    return (-log_probabilities * smoothed_distribution).sum()

# Step 62 - average_loss_over_non_pad_tokens
import torch

def average_loss_over_non_pad_tokens(total_loss, gold_token_ids, pad_id):
    # TODO: divide total_loss by the count of non-pad tokens in gold_token_ids
    denominator = (gold_token_ids != pad_id).sum()
    if denominator == 0: denominator = 1
    return total_loss / denominator

# Step 63 - compute_token_accuracy_ignoring_pad
import torch

def compute_token_accuracy_ignoring_pad(log_probabilities, gold_token_ids, pad_id):
    # TODO: argmax over vocab, compare to gold, average over non-pad positions only
    if (gold_token_ids != pad_id).sum() == 0: return torch.tensor(0)
    return ((logp.argmax(dim = -1) == gold_token_ids) & (
        gold_token_ids != pad_id)).sum() / (
        gold_token_ids != pad_id).sum()

# Step 64 - initialize_adam_optimizer_state
import torch

def initialize_adam_optimizer_state(parameter_list):
    """Allocate Adam m, v zero buffers and a step counter t=0."""
    # TODO: allocate zero buffers for first and second moments, plus step counter
    return {
        'm':[torch.full(p.shape, 0.0) for p in parameter_list],
        'v':[torch.full(p.shape, 0.0) for p in parameter_list],
        't': 0
    }

# Step 65 - update_adam_first_moment
import torch

def update_adam_first_moment(m_prev, grad, beta1):
    """Return m_t = beta1 * m_prev + (1 - beta1) * grad."""
    # TODO: apply the Adam first-moment EMA update and return the new tensor
    return beta1 * m_prev + (1 - beta1) * grad

# Step 66 - update_adam_second_moment
import torch

def update_adam_second_moment(v_prev, grad, beta2):
    """Return v_t = beta2 * v_prev + (1 - beta2) * grad ** 2."""
    # TODO: apply Adam's EMA update for the second moment of the gradient
    return beta2 * v_prev + (1 - beta2) * grad ** 2

# Step 67 - apply_adam_bias_correction
import torch

def apply_adam_bias_correction(m_t, v_t, beta1, beta2, step):
    """Return bias-corrected (m_hat, v_hat) for Adam at the given step."""
    # TODO: divide each moment by (1 - beta**step) using its respective beta
    return m_t / (1 - beta1 ** step), v_t / (1 - beta2 ** step)

# Step 68 - compute_adam_parameter_update
import torch

def compute_adam_parameter_update(m_hat, v_hat, learning_rate, epsilon):
    """Return delta = learning_rate * m_hat / (sqrt(v_hat) + epsilon); the caller subtracts it."""
    # TODO: compute the Adam step from the bias-corrected moments without tracking gradients
    with torch.no_grad():
        return learning_rate * m_hat / (torch.sqrt(v_hat) + epsilon)

# Step 69 - apply_adam_step_to_all_parameters
import torch

def apply_adam_step_to_all_parameters(parameter_list, optimizer_state, learning_rate, 
    beta1=0.9, beta2=0.98, epsilon=1e-9):
    # TODO: increment t, then for each param with a grad update m, v, bias-correct, and subtract delta in place.
    optimizer_state['t'] = optimizer_state['t'] + 1
    step = optimizer_state['t']

    for i, p in enumerate(parameter_list):
        m_prev = optimizer_state['m'][i]
        v_prev = optimizer_state['v'][i]        
        if p.grad is None: continue
        m_t = update_adam_first_moment(m_prev, p.grad, beta1)
        v_t = update_adam_second_moment(v_prev, p.grad, beta2)
        optimizer_state['m'][i] = m_t
        optimizer_state['v'][i] = v_t
        m_hat, v_hat = apply_adam_bias_correction(m_t, v_t, beta1, beta2, step)
        delta = compute_adam_parameter_update(m_hat, v_hat, learning_rate, epsilon)
        with torch.no_grad():
            p -= delta

    return optimizer_state

# Step 70 - zero_all_parameter_gradients
import torch

def zero_all_parameter_gradients(parameter_list):
    """Clear the .grad of every parameter tensor before the next backward pass."""
    # TODO: clear the accumulated gradient on every parameter tensor in the list
    for p in parameter_list:
        p.grad = None

# Step 71 - compute_batch_training_loss
def compute_batch_training_loss(src_batch, tgt_batch, model_params, config):
    """One teacher-forced forward pass -> label-smoothed KL loss averaged over non-pad tokens.

    model_params (read only; the same dict run_transformer_forward takes):
      src_embedding, tgt_embedding, output_projection, encoder_layers, decoder_layers
    config keys:
      pad_id, start_id, vocab_size, smoothing, num_heads
    """

    pad_id, start_id, vocab_size, smoothing, num_heads = (
      config['pad_id'],config['start_id'],config['vocab_size'],
      config['smoothing'],config['num_heads']
    )

    batch_size = tgt_batch.size(0)
    tgt_len = tgt_batch.size(1)

    tgt_ids = shift_targets_right_with_start_token(tgt_batch, start_id)

    a = run_transformer_forward(src_batch, tgt_ids, model_params, num_heads, pad_id)

    smoothed = build_uniform_smoothing_distribution((batch_size, tgt_len, vocab_size), vocab_size, smoothing)
    smoothed = set_confidence_on_gold_tokens(smoothed, tgt_batch, 1 - smoothing)
    smoothed = zero_pad_column_and_pad_token_rows(smoothed, tgt_batch, pad_id)
    
    loss = compute_label_smoothed_kl_loss(a, smoothed)
    return average_loss_over_non_pad_tokens(loss, tgt_batch, pad_id)

# Step 72 - run_training_step_with_backprop
import torch

def run_training_step_with_backprop(src_batch, tgt_batch, parameter_list, model_params, 
    optimizer_state, step_number, config):
    """Run one training iteration: zero grads, forward, backward, Noam LR, Adam step.

    Returns the scalar loss value for the step as a Python float.
    """
    # TODO: zero grads, compute loss, backward, look up Noam LR, apply Adam step
    zero_all_parameter_gradients(parameter_list)
    loss = compute_batch_training_loss(src_batch, tgt_batch, model_params, config)
    loss.backward()
    lr = compute_noam_learning_rate(step_number, config['d_model'], 
        config['warmup_steps'])
    apply_adam_step_to_all_parameters(parameter_list, optimizer_state,
        lr)

    return loss.item()

# Step 73 - run_training_loop_for_steps
import numpy as np

def run_training_loop_for_steps(batches, parameter_list, model_params, 
    optimizer_state, num_steps, config):
    """Run num_steps training iterations, cycling through batches, and return per-step losses."""
    # TODO: iterate for num_steps steps, calling run_training_step_with_backprop each time
    
    num_batch = len(batches)
    return [run_training_step_with_backprop(
        batches[i%num_batch][0], batches[i%num_batch][1], 
        parameter_list, model_params, optimizer_state, 
        i+1,config
    )
    for i in range(num_steps)]

# Step 74 - pick_next_token_by_argmax
import torch

def pick_next_token_by_argmax(final_step_logits):
    """Greedy: return argmax token id per batch row.

    final_step_logits: FloatTensor of shape (batch, vocab_size)
    returns: LongTensor of shape (batch,)
    """
    return final_step_logits.argmax(dim = -1)

# Step 75 - compute_length_penalty
def compute_length_penalty(sequence_length, alpha):
    # TODO: return the Google NMT length penalty for the given sequence_length and alpha.
    return ((5 + sequence_length) / 6)**alpha

# Step 76 - compute_candidate_scores
import torch

def compute_candidate_scores(beam_scores, next_token_log_probs):
    # TODO: add each beam's running log-prob to its row of next-token log probs.
    return beam_scores.unsqueeze(-1) + next_token_log_probs

# Step 77 - select_top_k_candidates
import torch

def select_top_k_candidates(candidate_scores, k):
    # TODO: pick the top k (beam_index, token_id, score) triples from candidate_scores

    num_beams, vocab_size = candidate_scores.shape

    I, J = torch.meshgrid(
        torch.arange(num_beams, device=candidate_scores.device),
        torch.arange(vocab_size, device=candidate_scores.device),
        indexing='ij'
    )

    scores = candidate_scores.flatten()
    beam_indices = I.flatten()
    token_ids = J.flatten()

    top_scores, top_indices = torch.topk(scores, k)

    return {
        'beam_indices': beam_indices[top_indices],
        'token_ids': token_ids[top_indices],
        'scores': top_scores
    }

# Step 78 - append_tokens_to_beam_sequences
import torch

def append_tokens_to_beam_sequences(beam_sequences, beam_indices, token_ids):
    # TODO: gather parent beam rows and append the new token ids as the last column
    return torch.cat((beam_sequences[beam_indices], token_ids.unsqueeze(1)), dim=-1)

# Step 79 - mark_finished_beams
import torch

def mark_finished_beams(token_ids, finished_flags, end_token_id):
    # TODO: return updated boolean finished flags for each beam given the new token ids
    return finished_flags | (token_ids == end_token_id)

# Step 80 - select_best_finished_beam
def select_best_finished_beam(finished_sequences, finished_scores, alpha):
    # TODO: return the finished beam with the highest length-penalized score
    import numpy as np
    best_score = - np.inf
    best_seq = finished_sequences[0]
    for seq, score in zip(finished_sequences, finished_scores):
        s = score / compute_length_penalty(len(seq), alpha)
        if s > best_score:
            best_score = s
            best_seq = seq

    return {
        'sequence':best_seq,
        'score':best_score,
    }

