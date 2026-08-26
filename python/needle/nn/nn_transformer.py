"""Transformer building blocks."""
import math
import numpy as np
from typing import List, Optional
from needle.autograd import Tensor
from needle import ops
import needle.init as init
from .nn_basic import Parameter, Module, Linear, Dropout, LayerNorm1d, Sequential, ReLU
from .nn_sequence import Embedding


class MultiHeadAttention(Module):
    def __init__(self, d_model, num_heads, dropout=0.0, device=None, dtype="float32"):
        """
        Multi-head scaled dot-product attention.

        Parameters:
        d_model - total model dimension (must be divisible by num_heads)
        num_heads - number of attention heads
        dropout - dropout probability applied to the attention weights

        Variables:
        W_q, W_k, W_v, W_o - Linear projections, each (d_model, d_model)
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        ### BEGIN YOUR SOLUTION
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = Linear(d_model, d_model, device=device, dtype=dtype)
        self.W_k = Linear(d_model, d_model, device=device, dtype=dtype)
        self.W_v = Linear(d_model, d_model, device=device, dtype=dtype)
        self.W_o = Linear(d_model, d_model, device=device, dtype=dtype)
        self.dropout = Dropout(dropout)
        ### END YOUR SOLUTION

    def forward(self, q: Tensor, k: Tensor, v: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        Inputs:
        q of shape (batch, seq_q, d_model)
        k of shape (batch, seq_k, d_model)
        v of shape (batch, seq_k, d_model)
        mask of shape broadcastable to (batch, num_heads, seq_q, seq_k), additive
            (i.e., contains 0 where attention is allowed, a large negative
            number where it is not)

        Output:
        out of shape (batch, seq_q, d_model)
        """
        ### BEGIN YOUR SOLUTION
        batch, seq_q, _ = q.shape
        _, seq_k, _ = k.shape

        Q = self.W_q(q.reshape((batch * seq_q, self.d_model))).reshape((batch, seq_q, self.d_model))
        K = self.W_k(k.reshape((batch * seq_k, self.d_model))).reshape((batch, seq_k, self.d_model))
        V = self.W_v(v.reshape((batch * seq_k, self.d_model))).reshape((batch, seq_k, self.d_model))

        Q = Q.reshape((batch, seq_q, self.num_heads, self.d_k)).transpose((1, 2))
        K = K.reshape((batch, seq_k, self.num_heads, self.d_k)).transpose((1, 2))
        V = V.reshape((batch, seq_k, self.num_heads, self.d_k)).transpose((1, 2))

        scores = ops.batch_matmul(Q, K.transpose()) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores + mask.broadcast_to(scores.shape)

        attn = ops.softmax(scores, axis=-1)
        attn = self.dropout(attn)

        out = ops.batch_matmul(attn, V)
        out = out.transpose((1, 2)).reshape((batch * seq_q, self.d_model))

        return self.W_o(out).reshape((batch, seq_q, self.d_model))
        ### END YOUR SOLUTION


class EncoderLayer(Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.0, device=None, dtype="float32"):
        """
        A single Transformer encoder layer: self-attention, then a
        position-wise feedforward network, each wrapped in a residual
        connection followed by LayerNorm (post-norm, as in "Attention Is
        All You Need").

        Parameters:
        d_model - model dimension
        num_heads - number of attention heads
        d_ff - hidden dimension of the feedforward network
        dropout - dropout probability
        """
        super().__init__()
        self.d_model = d_model
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout, device=device, dtype=dtype)
        self.norm1 = LayerNorm1d(d_model, device=device, dtype=dtype)
        self.norm2 = LayerNorm1d(d_model, device=device, dtype=dtype)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.ff = Sequential(
            Linear(d_model, d_ff, device=device, dtype=dtype),
            ReLU(),
            Linear(d_ff, d_model, device=device, dtype=dtype),
        )

    def _apply_norm(self, norm: Module, x: Tensor) -> Tensor:
        """LayerNorm1d only accepts 2D input; flatten (batch, seq, d_model) -> (batch*seq, d_model) and back."""
        batch, seq, d = x.shape
        return norm(x.reshape((batch * seq, d))).reshape((batch, seq, d))

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        Inputs:
        x of shape (batch, seq, d_model)
        mask - additive attention mask, broadcastable to (batch, num_heads, seq, seq)

        Output:
        out of shape (batch, seq, d_model)
        """
        attn_out = self.self_attn(x, x, x, mask)
        x = self._apply_norm(self.norm1, x + self.dropout1(attn_out))

        batch, seq, d = x.shape
        ff_out = self.ff(x.reshape((batch * seq, d))).reshape((batch, seq, d))
        x = self._apply_norm(self.norm2, x + self.dropout2(ff_out))
        return x


class PositionalEncoding(Module):
    def __init__(self, d_model, max_len=5000, dropout=0.0, device=None, dtype="float32"):
        """
        Fixed (non-learned) sinusoidal positional encoding, added to token
        embeddings so the model has access to sequence order.
        """
        super().__init__()
        self.device = device
        self.dtype = dtype
        self.dropout = Dropout(dropout)

        pe = np.zeros((max_len, d_model), dtype=dtype)
        position = np.arange(0, max_len).reshape(-1, 1)
        div_term = np.exp(np.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.pe = pe  # plain numpy array; not a Parameter, never trained

    def forward(self, x: Tensor) -> Tensor:
        """
        Input: x of shape (batch, seq, d_model)
        Output: same shape, with positional encodings added
        """
        batch, seq, d = x.shape
        pe_slice = Tensor(self.pe[:seq], device=self.device, dtype=self.dtype)
        pe_slice = pe_slice.reshape((1, seq, d)).broadcast_to((batch, seq, d))
        return self.dropout(x + pe_slice)


class Encoder(Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers,
                 max_len=5000, dropout=0.0, device=None, dtype="float32"):
        """
        Full Transformer encoder: token embedding + positional encoding,
        followed by a stack of EncoderLayers.
        """
        super().__init__()
        self.d_model = d_model
        self.token_embedding = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len, dropout=dropout, device=device, dtype=dtype)
        self.layers = [
            EncoderLayer(d_model, num_heads, d_ff, dropout=dropout, device=device, dtype=dtype)
            for _ in range(num_layers)
        ]

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        Input: x of shape (batch, seq) containing token indices
        Output: out of shape (batch, seq, d_model)
        """
        # Embedding is (seq_len, bs) -> (seq_len, bs, d_model); bridge to batch-first.
        emb = self.token_embedding(x.transpose()).transpose((0, 1))
        emb = emb * math.sqrt(self.d_model)
        out = self.pos_encoding(emb)
        for layer in self.layers:
            out = layer(out, mask)
        return out


class DecoderLayer(Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.0, device=None, dtype="float32"):
        """
        A single Transformer decoder layer: masked self-attention, then
        cross-attention over the encoder's output ("memory"), then a
        position-wise feedforward network -- each wrapped in a residual
        connection followed by LayerNorm (post-norm).
        """
        super().__init__()
        self.d_model = d_model
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout, device=device, dtype=dtype)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout, device=device, dtype=dtype)
        self.norm1 = LayerNorm1d(d_model, device=device, dtype=dtype)
        self.norm2 = LayerNorm1d(d_model, device=device, dtype=dtype)
        self.norm3 = LayerNorm1d(d_model, device=device, dtype=dtype)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.dropout3 = Dropout(dropout)
        self.ff = Sequential(
            Linear(d_model, d_ff, device=device, dtype=dtype),
            ReLU(),
            Linear(d_ff, d_model, device=device, dtype=dtype),
        )

    def _apply_norm(self, norm: Module, x: Tensor) -> Tensor:
        batch, seq, d = x.shape
        return norm(x.reshape((batch * seq, d))).reshape((batch, seq, d))

    def forward(self, x: Tensor, memory: Tensor,
                src_mask: Optional[Tensor] = None, tgt_mask: Optional[Tensor] = None) -> Tensor:
        """
        Inputs:
        x of shape (batch, tgt_seq, d_model) - decoder input
        memory of shape (batch, src_seq, d_model) - encoder output
        src_mask - additive mask for cross-attention, broadcastable to (batch, num_heads, tgt_seq, src_seq)
        tgt_mask - additive mask for self-attention (typically causal),
            broadcastable to (batch, num_heads, tgt_seq, tgt_seq)

        Output:
        out of shape (batch, tgt_seq, d_model)
        """
        attn_out = self.self_attn(x, x, x, tgt_mask)
        x = self._apply_norm(self.norm1, x + self.dropout1(attn_out))

        cross_out = self.cross_attn(x, memory, memory, src_mask)
        x = self._apply_norm(self.norm2, x + self.dropout2(cross_out))

        batch, seq, d = x.shape
        ff_out = self.ff(x.reshape((batch * seq, d))).reshape((batch, seq, d))
        x = self._apply_norm(self.norm3, x + self.dropout3(ff_out))
        return x


class Decoder(Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers,
                 max_len=5000, dropout=0.0, device=None, dtype="float32"):
        """
        Full Transformer decoder: token embedding + positional encoding,
        a stack of DecoderLayers, then a final linear projection to
        vocabulary logits.
        """
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.token_embedding = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len, dropout=dropout, device=device, dtype=dtype)
        self.layers = [
            DecoderLayer(d_model, num_heads, d_ff, dropout=dropout, device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.output_proj = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, x: Tensor, memory: Tensor,
                src_mask: Optional[Tensor] = None, tgt_mask: Optional[Tensor] = None) -> Tensor:
        """
        Inputs:
        x of shape (batch, tgt_seq) containing target token indices
        memory of shape (batch, src_seq, d_model) - encoder output
        src_mask, tgt_mask - see DecoderLayer

        Output:
        logits of shape (batch*tgt_seq, vocab_size)
        """
        emb = self.token_embedding(x.transpose()).transpose((0, 1))
        emb = emb * math.sqrt(self.d_model)
        out = self.pos_encoding(emb)
        for layer in self.layers:
            out = layer(out, memory, src_mask, tgt_mask)

        batch, seq, d = out.shape
        logits = self.output_proj(out.reshape((batch * seq, d)))
        return logits


class EncoderDecoder(Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model, num_heads, d_ff,
                 num_encoder_layers, num_decoder_layers, max_len=5000, dropout=0.0,
                 device=None, dtype="float32"):
        """
        A full encoder-decoder Transformer (e.g. for sequence-to-sequence
        translation): an Encoder over the source sequence, and a Decoder
        that attends both to its own (causally-masked) history and to the
        encoder's output.
        """
        super().__init__()
        self.encoder = Encoder(src_vocab_size, d_model, num_heads, d_ff, num_encoder_layers,
                                max_len=max_len, dropout=dropout, device=device, dtype=dtype)
        self.decoder = Decoder(tgt_vocab_size, d_model, num_heads, d_ff, num_decoder_layers,
                                max_len=max_len, dropout=dropout, device=device, dtype=dtype)

    def forward(self, src: Tensor, tgt: Tensor,
                src_mask: Optional[Tensor] = None, tgt_mask: Optional[Tensor] = None) -> Tensor:
        """
        Inputs:
        src of shape (batch, src_seq) - source token indices
        tgt of shape (batch, tgt_seq) - target token indices (typically shifted right)
        src_mask - additive padding mask for the source sequence, used both
            in the encoder's self-attention and the decoder's cross-attention,
            broadcastable to (batch, num_heads, *, src_seq)
        tgt_mask - additive mask for the decoder's self-attention (causal,
            optionally combined with target padding), broadcastable to
            (batch, num_heads, tgt_seq, tgt_seq)

        Output:
        logits of shape (batch*tgt_seq, tgt_vocab_size)
        """
        memory = self.encoder(src, src_mask)
        return self.decoder(tgt, memory, src_mask, tgt_mask)


def make_causal_mask(seq_len: int, device=None, dtype: str = "float32") -> Tensor:
    """
    Additive causal (subsequent-position) mask of shape (1, 1, seq_len, seq_len):
    0 where attention is allowed, a large negative number where it is not
    (position i may only attend to positions <= i).
    """
    mask = np.triu(np.ones((seq_len, seq_len), dtype=dtype) * -1e9, k=1)
    return Tensor(mask.reshape(1, 1, seq_len, seq_len), device=device, dtype=dtype)


def make_padding_mask(pad_mask: np.ndarray, device=None, dtype: str = "float32") -> Tensor:
    """
    Converts a boolean/0-1 padding mask of shape (batch, seq), where 1
    marks a real token and 0 marks padding, into an additive attention
    mask of shape (batch, 1, 1, seq), broadcastable to
    (batch, num_heads, query_seq, seq).
    """
    batch, seq = pad_mask.shape
    additive = (1.0 - pad_mask.astype(dtype)) * -1e9
    return Tensor(additive.reshape(batch, 1, 1, seq), device=device, dtype=dtype)


class DecoderOnlyLM(Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers,
                 max_len=5000, dropout=0.0, device=None, dtype="float32"):
        """
        A GPT-style decoder-only language model: token embedding +
        positional encoding, followed by a stack of causally-masked
        self-attention blocks (reusing EncoderLayer -- there is no
        cross-attention/encoder memory here, unlike DecoderLayer), then a
        final linear projection to vocabulary logits.
        """
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.device = device
        self.dtype = dtype
        self.token_embedding = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len, dropout=dropout, device=device, dtype=dtype)
        self.layers = [
            EncoderLayer(d_model, num_heads, d_ff, dropout=dropout, device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.output_proj = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        Input:
        x of shape (batch, seq) containing token indices
        mask - additive self-attention mask; if None, a causal mask is
            built automatically for this sequence length

        Output:
        logits of shape (batch*seq, vocab_size)
        """
        _, seq = x.shape
        if mask is None:
            mask = make_causal_mask(seq, device=self.device, dtype=self.dtype)

        emb = self.token_embedding(x.transpose()).transpose((0, 1))
        emb = emb * math.sqrt(self.d_model)
        out = self.pos_encoding(emb)
        for layer in self.layers:
            out = layer(out, mask)

        b, s, d = out.shape
        logits = self.output_proj(out.reshape((b * s, d)))
        return logits
