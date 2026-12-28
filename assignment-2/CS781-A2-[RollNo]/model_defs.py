import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_LEN_HI = 30
class RNNCell(nn.Module):
    """A single timestep of a Vanilla RNN Cell.

    Formula: h_t = tanh(W_ih @ x_t + b_ih + W_hh @ h_{t-1} + b_hh)
    """

    def __init__(self, input_size: int, hidden_size: int):
        """
        Args:
            input_size (int): Dimension of input token embeddings (e.g., 128).
            hidden_size (int): Dimension of hidden memory state h_t (e.g., 256).
        """
        super().__init__()
        # Input-to-Hidden projection (contains W_ih and b_ih)
        self.x2h = nn.Linear(input_size, hidden_size)

        # Hidden-to-Hidden projection (contains W_hh and b_hh)
        self.h2h = nn.Linear(hidden_size, hidden_size)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """Processes a single timestep t.

        Args:
            x_t (torch.Tensor): Current token embeddings of shape [batch_size, input_size]
            h_prev (torch.Tensor): Previous hidden state of shape [batch_size, hidden_size]

        Returns:
            torch.Tensor: Updated hidden state h_t of shape [batch_size, hidden_size]
        """
        # Sum the linear transformations and squash through tanh
        h_t = torch.tanh(self.x2h(x_t) + self.h2h(h_prev))
        return h_t

class LSTMCell(nn.Module):
    """A single timestep of an LSTM Cell.

    Uses packed linear transformations for efficiency.
    """

    def __init__(self, input_size: int, hidden_size: int):
        """
        Args:
            input_size (int): Dimension of input token embeddings.
            hidden_size (int): Dimension of hidden state h_t and cell state c_t.
        """
        super().__init__()
        self.hidden_size = hidden_size

        # Packed Input-to-Gates Linear Layer (computes f, i, g, o at once)
        self.x2g = nn.Linear(input_size, 4 * hidden_size)

        # Packed Recurrent-to-Gates Linear Layer (computes f, i, g, o at once)
        self.h2g = nn.Linear(hidden_size, 4 * hidden_size)

    def forward(self, x_t: torch.Tensor, state: tuple) -> tuple[torch.Tensor, torch.Tensor]:
        """Processes a single timestep t.

        Args:
            x_t (torch.Tensor): Tensor of shape [batch_size, input_size]
            state (tuple): Pair of (h_prev, c_prev), each of shape [batch_size, hidden_size]

        Returns:
            tuple: (h_t, c_t), each of shape [batch_size, hidden_size]
        """
        h_prev, c_prev = state

        # 1. Compute pre-activations for all 4 gates in a single matrix operation
        gates = self.x2g(x_t) + self.h2g(h_prev)

        # 2. Split the packed gates into 4 equal chunks
        f_pre, i_pre, g_pre, o_pre = gates.chunk(4, dim=-1)

        # 3. Apply appropriate activation functions
        f_t = torch.sigmoid(f_pre)

        i_t = torch.sigmoid(i_pre)

        g_t = torch.tanh(g_pre)

        o_t = torch.sigmoid(o_pre)

        # 4. Perform additive cell state update
        c_t = f_t * c_prev + i_t * g_t

        # 5. Compute hidden state
        h_t = o_t * torch.tanh(c_t)

        return (h_t, c_t)

class GRUCell(nn.Module):
    """A single timestep of a Gated Recurrent Unit (GRU) Cell.

    Formula:
        z_t = sigmoid(W_iz @ x_t + b_iz + W_hz @ h_{t-1} + b_hz)
        r_t = sigmoid(W_ir @ x_t + b_ir + W_hr @ h_{t-1} + b_hr)
        n_t = tanh(W_in @ x_t + b_in + r_t * (W_hn @ h_{t-1} + b_hn))
        h_t = (1 - z_t) * n_t + z_t * h_{t-1}
    """

    def __init__(self, input_size: int, hidden_size: int):
        """
        Args:
            input_size (int): Dimension of input token embeddings.
            hidden_size (int): Dimension of the hidden memory state h_t.
        """
        super().__init__()
        self.hidden_size = hidden_size

        # Update Gate (z) Linear Layers
        self.x2z = nn.Linear(input_size, hidden_size)
        self.h2z = nn.Linear(hidden_size, hidden_size)

        # Reset Gate (r) Linear Layers
        self.x2r = nn.Linear(input_size, hidden_size)
        self.h2r = nn.Linear(hidden_size, hidden_size)

        # Candidate State (n) Linear Layers
        self.x2n = nn.Linear(input_size, hidden_size)
        self.h2n = nn.Linear(hidden_size, hidden_size)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """Processes a single timestep t.

        Args:
            x_t (torch.Tensor): Current input tensor of shape [batch_size, input_size]
            h_prev (torch.Tensor): Previous hidden state of shape [batch_size, hidden_size]

        Returns:
            torch.Tensor: Updated hidden state h_t of shape [batch_size, hidden_size]
        """
        # 1. Compute Update Gate (z_t) and Reset Gate (r_t) using sigmoid
        z_t = torch.sigmoid(self.x2z(x_t) + self.h2z(h_prev))

        r_t = torch.sigmoid(self.x2r(x_t) + self.h2r(h_prev))

        # 2. Compute Candidate State (n_t), masking previous state with reset gate
        n_t = torch.tanh(self.x2n(x_t) + r_t * self.h2n(h_prev))

        # 3. Interpolate between past state and new candidate state
        h_t = (1.0 - z_t) * n_t + z_t * h_prev

        return h_t

class RecurrentEncoder(nn.Module):
    """A generic, multi-layer, optionally-bidirectional recurrent encoder.

    Compatible with from-scratch RNNCell, LSTMCell, and GRUCell implementations.
    """

    def __init__(self, cell_cls: type, input_size: int, hidden_size: int, num_layers: int=1, bidirectional: bool=False, is_lstm: bool=False):
        """
        Args:
            cell_cls (type): Class reference (RNNCell, LSTMCell, or GRUCell).
            input_size (int): Dimension of input embeddings.
            hidden_size (int): Hidden state dimension for every cell.
            num_layers (int): Number of stacked layers (default: 1).
            bidirectional (bool): If True, runs forward and backward passes (default: False).
            is_lstm (bool): Set to True for LSTMCell to handle the (h, c) tuple state.
        """
        super().__init__()
        self.num_layers = num_layers

        self.bidirectional = bidirectional

        self.hidden_size = hidden_size

        self.is_lstm = is_lstm

        self.num_directions = 2 if bidirectional else 1

        self.cells = nn.ModuleList()

        for l in range(num_layers):
            in_dim = input_size if l == 0 else hidden_size * self.num_directions

            for _dir in range(self.num_directions):
                self.cells.append(cell_cls(in_dim, hidden_size))

    def _run_direction(self, cell: nn.Module, x: torch.Tensor, reverse: bool):
        """Unrolls a single cell over a sequence in one direction."""
        batch_size, seq_len, _ = x.shape

        device = x.device

        h = torch.zeros(batch_size, self.hidden_size, device=device)

        c = torch.zeros(batch_size, self.hidden_size, device=device) if self.is_lstm else None

        steps = range(seq_len - 1, -1, -1) if reverse else range(seq_len)

        outputs = [None] * seq_len

        for t in steps:
            x_t = x[:, t, :]

            if self.is_lstm:
                h, c = cell(x_t, (h, c))
            else:
                h = cell(x_t, h)

            outputs[t] = h

        stacked_outputs = torch.stack(outputs, dim=1)

        final_state = (h, c) if self.is_lstm else h
        return (stacked_outputs, final_state)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x (torch.Tensor): Input tensor of shape [batch_size, seq_len, input_size]

        Returns:
            layer_input (torch.Tensor): Top layer outputs [batch_size, seq_len, hidden_size * num_directions]
            final_h (torch.Tensor): Top layer final hidden state [batch_size, hidden_size * num_directions]
        """
        layer_input = x

        cell_idx = 0

        final_h = []

        for l in range(self.num_layers):
            dir_outputs, dir_finals = [], []

            for d in range(self.num_directions):
                cell = self.cells[cell_idx]

                cell_idx = cell_idx + 1

                is_reverse = bool(self.bidirectional and d == 1)

                out, final = self._run_direction(cell, layer_input, is_reverse)

                dir_outputs.append(out)

                h_final = final[0] if self.is_lstm else final

                dir_finals.append(h_final)

            layer_input = torch.cat(dir_outputs, dim=-1)

            final_h = torch.cat(dir_finals, dim=-1)

        return (layer_input, final_h)

class EmotionClassifier(nn.Module):
    """Complete classification model wrapping Embedding + RecurrentEncoder + Linear Head."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_size: int, num_classes: int, cell_cls: type, num_layers: int, bidirectional: bool, is_lstm: bool):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.encoder = RecurrentEncoder(
            cell_cls, input_size=emb_dim, hidden_size=hidden_size,
            num_layers=num_layers, bidirectional=bidirectional, is_lstm=is_lstm,
        )
        classifier_in_dim = hidden_size * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(classifier_in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Tensor of token IDs [batch_size, seq_len]
        Returns:
            logits (torch.Tensor): Unnormalized class scores [batch_size, num_classes]
        """
        embeds = self.embedding(x)
        _, final_hidden = self.encoder(embeds)
        logits = self.fc(self.dropout(final_hidden))
        return logits

class Encoder(nn.Module):
    """2-Layer Bidirectional GRU Encoder.

    Reuses Q1's generic RecurrentEncoder structure with cell_cls=GRUCell, num_layers=2, bidirectional=True.
    """

    def __init__(self, vocab_size: int, emb_dim: int, hidden_size: int, num_layers: int = 2):
        """
        Args:
            vocab_size (int): Size of the English vocabulary.
            emb_dim (int): Embedding dimension.
            hidden_size (int): Hidden dimension for GRU cells.
            num_layers (int): Number of stacked recurrent layers (default: 2).
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        self.rnn = nn.GRU(emb_dim, hidden_size, num_layers=num_layers,
                          batch_first=True, bidirectional=True, dropout=0.2 if num_layers > 1 else 0.0)

        self.bridge = nn.Linear(2 * hidden_size, hidden_size)

    def forward(self, src: torch.Tensor):
        """
        Args:
            src (torch.Tensor): English token IDs of shape [batch_size, src_len]

        Returns:
            outputs (torch.Tensor): Per-step hidden states [batch_size, src_len, hidden_size * 2]
            dec_h0 (torch.Tensor): Initialized state for decoder [batch_size, hidden_size]
        """
        emb = self.embedding(src)

        outputs, final_h = self.rnn(emb)

        # final_h[-2] = top-layer forward state, final_h[-1] = top-layer backward state
        dec_h0 = torch.tanh(self.bridge(torch.cat([final_h[-2], final_h[-1]], dim=-1)))

        return (outputs, dec_h0)

class DecoderStep(nn.Module):
    """Step-wise 2-Layer Unidirectional GRU Decoder."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_size: int, num_layers: int = 2):
        """
        Args:
            vocab_size (int): Size of the Hindi target vocabulary.
            emb_dim (int): Embedding dimension.
            hidden_size (int): Hidden state dimension.
            num_layers (int): Number of stacked layers (default: 2).
        """
        super().__init__()
        self.num_layers = num_layers

        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        # Layer 0 consumes the embedding, upper layers consume the previous layer's hidden state.
        self.cells = nn.ModuleList([
            nn.GRUCell(emb_dim if l == 0 else hidden_size, hidden_size)
            for l in range(num_layers)
        ])

        self.out = nn.Linear(hidden_size, vocab_size)

    def forward(self, tok: torch.Tensor, hidden_states: list[torch.Tensor]):
        """Advances decoder by exactly one step t.

        Args:
            tok (torch.Tensor): Tensor of input token IDs [batch_size]
            hidden_states (list[torch.Tensor]): Hidden states for each layer, each [batch_size, hidden_size]

        Returns:
            logits (torch.Tensor): Unnormalized vocabulary scores [batch_size, hi_vocab_size]
            new_states (list[torch.Tensor]): Updated hidden states for the next step
        """
        x = self.embedding(tok)

        new_states = []

        inp = x

        for l, cell in enumerate(self.cells):
            h = hidden_states[l]

            h = cell(inp, h)

            inp = h

            new_states.append(h)

        logits = self.out(new_states[-1])

        return (logits, new_states)

class Seq2Seq(nn.Module):
    """Wraps Encoder and DecoderStep with a Teacher-Forced Training Loop."""

    def __init__(self, encoder: Encoder, decoder: DecoderStep, num_layers: int = 2, is_lstm: bool = False):
        super().__init__()
        self.encoder = encoder

        self.decoder = decoder

        self.num_layers = num_layers

        # is_lstm only records whether the cell states are (h, c) tuples; the
        # decoder itself already knows how to consume each state representation.
        self.is_lstm = is_lstm

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor, teacher_forcing_ratio: float = 0.7):
        """
        Args:
            src (torch.Tensor): English source token IDs [batch_size, src_len]
            tgt_in (torch.Tensor): Hindi target input IDs (prefixed with <sos>) [batch_size, tgt_len]
            teacher_forcing_ratio (float): Probability of feeding ground truth token (default: 0.7)

        Returns:
            logits_seq (torch.Tensor): Output logits for all steps [batch_size, tgt_len, hi_vocab_size]
        """
        batch_size, tgt_len = tgt_in.shape

        _, dec_h0 = self.encoder(src)

        # For an LSTM encoder dec_h0 is the (h, c) tuple, so the same expression works for both.
        hidden_states = [dec_h0] * self.num_layers

        step_logits = []

        inp_tok = tgt_in[:, 0]

        for t in range(tgt_len):
            logits, hidden_states = self.decoder(inp_tok, hidden_states)

            step_logits.append(logits)

            if t + 1 < tgt_len:
                use_tf = random.random() < teacher_forcing_ratio

                if use_tf:
                    inp_tok = tgt_in[:, t + 1]
                else:
                    inp_tok = logits.argmax(dim=-1)

        return torch.stack(step_logits, dim=1)

class DotProductAttention(nn.Module):
    """Multiplicative / Dot-Product Attention (Luong et al., 2015).

    Formula:
        q = Linear(dec_hidden)             # Project query to match enc_hidden dim
        scores = q @ enc_outputs^T         # Dot product over source sequence
        weights = softmax(scores)          # Normalize over source timesteps
        context = weights @ enc_outputs    # Weighted sum of encoder outputs
    """

    def __init__(self, dec_hidden: int, enc_hidden: int):
        """
        Args:
            dec_hidden (int): Decoder hidden dimension H.
            enc_hidden (int): Encoder output dimension (2H for bidirectional).
        """
        super().__init__()
        self.proj = nn.Linear(dec_hidden, enc_hidden, bias=False)

    def forward(self, dec_hidden: torch.Tensor, enc_outputs: torch.Tensor, mask: torch.Tensor = None):
        """
        Args:
            dec_hidden (torch.Tensor): Current decoder query s_{t-1} [batch_size, dec_hidden]
            enc_outputs (torch.Tensor): Encoder states h_j [batch_size, src_len, enc_hidden]
            mask (torch.Tensor, optional): Binary mask [batch_size, src_len], 1 for real tokens, 0 for <pad>

        Returns:
            context (torch.Tensor): Context vector c_t [batch_size, enc_hidden]
            weights (torch.Tensor): Attention weights alpha_{t,j} [batch_size, src_len]
        """
        q = self.proj(dec_hidden).unsqueeze(1)                       # [B, 1, enc_hidden]

        scores = torch.bmm(q, enc_outputs.transpose(1, 2)).squeeze(1) # [B, src_len]

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        weights = F.softmax(scores, dim=-1)                           # [B, src_len]

        context = torch.bmm(weights.unsqueeze(1), enc_outputs).squeeze(1)   # [B, enc_hidden]

        return (context, weights)

class BahdanauAttention(nn.Module):
    """Additive Attention (Bahdanau et al., 2014).

    Formula:
        score = v_a^T * tanh(W_a * dec_hidden + U_a * enc_outputs)
    """

    def __init__(self, dec_hidden: int, enc_hidden: int, attn_dim: int = 128):
        """
        Args:
            dec_hidden (int): Decoder hidden dimension.
            enc_hidden (int): Encoder output dimension.
            attn_dim (int): Inner projection dimension A (default: 128).
        """
        super().__init__()
        self.W_a = nn.Linear(dec_hidden, attn_dim, bias=False)

        self.U_a = nn.Linear(enc_hidden, attn_dim, bias=False)

        self.v_a = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, dec_hidden: torch.Tensor, enc_outputs: torch.Tensor, mask: torch.Tensor = None):
        """Same interface as DotProductAttention for easy drop-in replacement."""
        q = self.W_a(dec_hidden).unsqueeze(1)                          # [B, 1, A]

        k = self.U_a(enc_outputs)                                      # [B, src_len, A]

        energy = torch.tanh(q + k)                                     # broadcast -> [B, src_len, A]

        scores = self.v_a(energy).squeeze(-1)                          # [B, src_len]

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        weights = F.softmax(scores, dim=-1)                            # [B, src_len]

        context = torch.bmm(weights.unsqueeze(1), enc_outputs).squeeze(1)   # [B, enc_hidden]

        return (context, weights)

class AttnDecoderStep(nn.Module):
    """Step-wise decoder augmented with dynamic attention and input feeding."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_size: int, enc_hidden: int, attention_module: nn.Module, num_layers: int = 2):
        super().__init__()
        self.num_layers = num_layers

        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        self.attention = attention_module

        self.cells = nn.ModuleList([
            nn.GRUCell(emb_dim + enc_hidden if l == 0 else hidden_size, hidden_size)
            for l in range(num_layers)
        ])

        self.out = nn.Linear(hidden_size + enc_hidden, vocab_size)

    def forward(self, tok: torch.Tensor, hidden_states: list, enc_outputs: torch.Tensor, mask: torch.Tensor = None):
        """
        Advances the attention decoder by exactly one step t.
        """
        x = self.embedding(tok)

        context, weights = self.attention(hidden_states[-1], enc_outputs, mask)

        # (input feeding: the attention context is concatenated to the *input* of layer 0)
        inp = torch.cat([x, context], dim=1)

        new_states = []

        for l, cell in enumerate(self.cells):
            h = hidden_states[l]

            h = cell(inp, h)

            new_states.append(h)

            inp = h

        logits = self.out(torch.cat([new_states[-1], context], dim=1))

        return (logits, new_states, weights)

class Seq2SeqAttn(nn.Module):
    """Full Seq2Seq wrapper integrating Encoder, Attention Decoder, Masking, and Greedy Inference."""

    def __init__(self, encoder: Encoder, decoder: AttnDecoderStep, num_layers: int = 2):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.num_layers = num_layers

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor, teacher_forcing_ratio: float = 0.7, return_attn: bool = False):
        enc_outputs, dec_h0 = self.encoder(src)
        mask = (src != stoi_en[PAD]).float()
        batch_size, tgt_len = tgt_in.shape
        hidden_states = [dec_h0] * self.num_layers
        logits_seq, attn_seq = [], []
        inp_tok = tgt_in[:, 0]

        for t in range(tgt_len):
            logits, hidden_states, weights = self.decoder(inp_tok, hidden_states, enc_outputs, mask)
            logits_seq.append(logits)
            attn_seq.append(weights)

            if t + 1 < tgt_len:
                # In training we sample gold tokens with probability `teacher_forcing_ratio`;
                # under model.eval() we always teacher-force so that the validation loss is
                # computed on the same conditioning distribution as the no-attention baseline.
                use_tf = (not self.training) or (random.random() < teacher_forcing_ratio)
                inp_tok = tgt_in[:, t + 1] if use_tf else logits.argmax(dim=-1)

        out = torch.stack(logits_seq, dim=1)
        if return_attn:
            return (out, torch.stack(attn_seq, dim=1))
        return out

    @torch.no_grad()
    def greedy_decode(self, src_tensor: torch.Tensor, max_len: int = MAX_LEN_HI):
        """Autoregressive decoding that returns predicted token IDs and attention weights for heatmaps."""
        self.eval()
        src_tensor = src_tensor.to(DEVICE)
        enc_outputs, dec_h0 = self.encoder(src_tensor)
        mask = (src_tensor != stoi_en[PAD]).float()
        hidden_states = [dec_h0] * self.num_layers
        inp_tok = torch.full((src_tensor.size(0),), stoi_hi[SOS], dtype=torch.long, device=DEVICE)

        out_tokens, out_attn = [], []
        for _ in range(max_len):
            logits, hidden_states, weights = self.decoder(inp_tok, hidden_states, enc_outputs, mask)
            inp_tok = logits.argmax(dim=-1)
            out_tokens.append(inp_tok.cpu())
            out_attn.append(weights.cpu())

        return (torch.stack(out_tokens, dim=1), torch.stack(out_attn, dim=1))

class CustomEncoder(nn.Module):
    """2-Layer Bidirectional Custom Encoder using custom recurrent cells."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_size: int, cell_cls: type, is_lstm: bool = False, num_layers: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        self.rnn = RecurrentEncoder(cell_cls, input_size=emb_dim, hidden_size=hidden_size,
                                    num_layers=num_layers, bidirectional=True, is_lstm=is_lstm)

        self.bridge = nn.Linear(2 * hidden_size, hidden_size)

        self.is_lstm = is_lstm

    def forward(self, src: torch.Tensor):
        emb = self.embedding(src)

        outputs, final_h_tensor = self.rnn(emb)

        dec_h0 = torch.tanh(self.bridge(final_h_tensor))

        if self.is_lstm:
            dec_c0 = torch.zeros_like(dec_h0)

            return (outputs, (dec_h0, dec_c0))
        else:
            return (outputs, dec_h0)

class CustomDecoderStep(nn.Module):
    """Step-wise 2-Layer Unidirectional Decoder using custom recurrent cells (RNNCell / LSTMCell / GRUCell)."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_size: int, cell_cls: type, is_lstm: bool = False, num_layers: int = 2):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.is_lstm = is_lstm

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        self.cells = nn.ModuleList([
            cell_cls(emb_dim if l == 0 else hidden_size, hidden_size)
            for l in range(num_layers)
        ])

        self.out = nn.Linear(hidden_size, vocab_size)

    def forward(self, tok: torch.Tensor, states: list):
        """
        Advances the decoder by exactly one timestep t.
        Args:
            tok (torch.Tensor): Current token IDs [batch_size]
            states (list): List of hidden states (or (h, c) tuples if LSTM) for each layer
        """
        x = self.embedding(tok)

        new_states = []

        inp = x

        for l, cell in enumerate(self.cells):
            if self.is_lstm:
                # Unpack previous (h, c) tuple state for layer l
                h_prev, c_prev = states[l]

                # Pass input and tuple state through the LSTM cell
                h_next, c_next = cell(inp, (h_prev, c_prev))

                # Append updated tuple to new_states and update inp for the next layer
                new_states.append((h_next, c_next))
                inp = h_next
            else:
                # Extract previous hidden state h for non-LSTM layer l
                h_prev = states[l]

                # Pass input and hidden state through the RNN/GRU cell
                h_next = cell(inp, h_prev)

                # Append updated hidden state to new_states and update inp for the next layer
                new_states.append(h_next)
                inp = h_next

        logits = self.out(new_states[-1][0] if self.is_lstm else new_states[-1])

        return logits, new_states

class NativeRNSEncoder(nn.Module):
    """2-Layer Bidirectional RNN Encoder using PyTorch's built-in nn.RNN."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_size: int, num_layers: int = 2):
        super().__init__()
        self.num_layers = num_layers

        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        self.rnn = nn.RNN(emb_dim, hidden_size, num_layers=num_layers,
                          batch_first=True, bidirectional=True,
                          dropout=0.2 if num_layers > 1 else 0.0)

        self.bridge = nn.Linear(2 * hidden_size, hidden_size)

    def forward(self, src: torch.Tensor):
        """
        Args:
            src (torch.Tensor): English token IDs [batch_size, src_len]
        Returns:
            outputs (torch.Tensor): Per-step hidden states [batch_size, src_len, hidden_size * 2]
            dec_h0 (torch.Tensor): Initialized decoder hidden state [batch_size, hidden_size]
        """
        # 1. Embed tokens: [batch_size, src_len, emb_dim]
        emb = self.embedding(src)

        # 2. Run cuDNN-accelerated RNN
        outputs, h_n = self.rnn(emb)

        # 3. Reshape h_n to isolate the top layer's forward and backward hidden states
        # Shape of h_n: [num_layers * 2, batch_size, hidden_size]
        h_n = h_n.view(self.num_layers, 2, -1, self.hidden_size)

        top_fwd = h_n[-1, 0]

        top_bwd = h_n[-1, 1]

        top_layer_combined = torch.cat([top_fwd, top_bwd], dim=-1)

        # 4. Project down for unidirectional decoder initialization via bridge layer + tanh
        dec_h0 = torch.tanh(self.bridge(top_layer_combined))

        return (outputs, dec_h0)

class NativeLSTMEncoder(nn.Module):
    """2-Layer Bidirectional LSTM Encoder using PyTorch's built-in nn.LSTM."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_size: int, num_layers: int = 2):
        super().__init__()
        self.num_layers = num_layers

        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        self.lstm = nn.LSTM(emb_dim, hidden_size, num_layers=num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=0.2 if num_layers > 1 else 0.0)

        self.bridge_h = nn.Linear(2 * hidden_size, hidden_size)

        self.bridge_c = nn.Linear(2 * hidden_size, hidden_size)

    def forward(self, src: torch.Tensor):
        """
        Args:
            src (torch.Tensor): English token IDs [batch_size, src_len]
        Returns:
            outputs (torch.Tensor): Per-step hidden states [batch_size, src_len, hidden_size * 2]
            tuple: (dec_h0, dec_c0) Initialized decoder states each of shape [batch_size, hidden_size]
        """
        # 1. Embed tokens: [batch_size, src_len, emb_dim]
        emb = self.embedding(src)

        # 2. Run cuDNN-accelerated LSTM
        outputs, (h_n, c_n) = self.lstm(emb)

        # 3. Isolate top layer's forward and backward states for h and c
        # h_n / c_n have shape [num_layers * 2, batch_size, hidden_size]
        top_fwd_h, top_bwd_h = h_n[-2], h_n[-1]

        top_fwd_c, top_bwd_c = c_n[-2], c_n[-1]

        # 4. Project down for unidirectional decoder initialization via bridge layers + tanh
        dec_h0 = torch.tanh(self.bridge_h(torch.cat([top_fwd_h, top_bwd_h], dim=-1)))

        dec_c0 = torch.tanh(self.bridge_c(torch.cat([top_fwd_c, top_bwd_c], dim=-1)))

        return (outputs, (dec_h0, dec_c0))

class NativeGRUEncoder(nn.Module):
    """2-Layer Bidirectional GRU Encoder using PyTorch's built-in nn.GRU."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_size: int, num_layers: int = 2):
        super().__init__()
        self.num_layers = num_layers

        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        self.gru = nn.GRU(emb_dim, hidden_size, num_layers=num_layers,
                          batch_first=True, bidirectional=True,
                          dropout=0.2 if num_layers > 1 else 0.0)

        self.bridge = nn.Linear(2 * hidden_size, hidden_size)

    def forward(self, src: torch.Tensor):
        """
        Args:
            src (torch.Tensor): English token IDs [batch_size, src_len]
        Returns:
            outputs (torch.Tensor): Per-step hidden states [batch_size, src_len, hidden_size * 2]
            dec_h0 (torch.Tensor): Initialized decoder hidden state [batch_size, hidden_size]
        """
        # 1. Embed tokens: [batch_size, src_len, emb_dim]
        emb = self.embedding(src)

        # 2. Run cuDNN-accelerated GRU
        outputs, h_n = self.gru(emb)

        # 3. Isolate top layer's forward and backward states
        # h_n has shape [num_layers * 2, batch_size, hidden_size]; the last layer's
        # forward/backward states are the final two entries.
        top_layer_combined = torch.cat([h_n[-2], h_n[-1]], dim=-1)

        # 4. Project down for unidirectional decoder initialization via bridge layer + tanh
        dec_h0 = torch.tanh(self.bridge(top_layer_combined))

        return (outputs, dec_h0)

class NativeRNNDecoderStep(nn.Module):
    """Step-wise plain decoder using built-in nn.RNNCell."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_size: int, num_layers: int = 2):
        super().__init__()
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        self.cells = nn.ModuleList([
            nn.RNNCell(emb_dim if l == 0 else hidden_size, hidden_size)
            for l in range(num_layers)
        ])

        self.out = nn.Linear(hidden_size, vocab_size)

    def forward(self, tok: torch.Tensor, hidden_states: list):
        x = self.embedding(tok)

        new_states = []

        inp = x

        for l, cell in enumerate(self.cells):
            h = hidden_states[l]

            h = cell(inp, h)

            inp = h

            new_states.append(h)

        logits = self.out(new_states[-1])
        return (logits, new_states)

class NativeLSTMDecoderStep(nn.Module):
    """Step-wise plain decoder using built-in nn.LSTMCell."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_size: int, num_layers: int = 2):
        super().__init__()
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        self.cells = nn.ModuleList([
            nn.LSTMCell(emb_dim if l == 0 else hidden_size, hidden_size)
            for l in range(num_layers)
        ])

        self.out = nn.Linear(hidden_size, vocab_size)

    def forward(self, tok: torch.Tensor, states: list):
        x = self.embedding(tok)

        new_states = []

        inp = x

        for l, cell in enumerate(self.cells):
            h, c = states[l]

            h, c = cell(inp, (h, c))

            inp = h

            new_states.append((h, c))

        logits = self.out(new_states[-1][0])
        return (logits, new_states)

class NativeGRUDecoderStep(nn.Module):
    """Step-wise plain decoder using built-in nn.GRUCell."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_size: int, num_layers: int = 2):
        super().__init__()
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        self.cells = nn.ModuleList([
            nn.GRUCell(emb_dim if l == 0 else hidden_size, hidden_size)
            for l in range(num_layers)
        ])

        self.out = nn.Linear(hidden_size, vocab_size)

    def forward(self, tok: torch.Tensor, hidden_states: list):
        x = self.embedding(tok)

        new_states = []

        inp = x

        for l, cell in enumerate(self.cells):
            h = hidden_states[l]

            h = cell(inp, h)

            inp = h

            new_states.append(h)

        logits = self.out(new_states[-1])
        return (logits, new_states)

class NativeAttnRNNDecoderStep(nn.Module):
    """Step-wise attention decoder using nn.RNNCell."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_size: int, enc_hidden: int, attention_module: nn.Module, num_layers: int = 2):
        super().__init__()
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        self.attention = attention_module

        self.cells = nn.ModuleList([
            nn.RNNCell(emb_dim + enc_hidden if l == 0 else hidden_size, hidden_size)
            for l in range(num_layers)
        ])

        self.out = nn.Linear(hidden_size + enc_hidden, vocab_size)

    def forward(self, tok: torch.Tensor, hidden_states: list, enc_outputs: torch.Tensor, mask: torch.Tensor = None):
        x = self.embedding(tok)

        context, weights = self.attention(hidden_states[-1], enc_outputs, mask)

        inp = torch.cat([x, context], dim=1)

        new_states = []

        for l, cell in enumerate(self.cells):
            h = hidden_states[l]

            h = cell(inp, h)

            inp = h

            new_states.append(h)

        logits = self.out(torch.cat([new_states[-1], context], dim=1))
        return (logits, new_states, weights)

class NativeAttnLSTMDecoderStep(nn.Module):
    """Step-wise attention decoder using nn.LSTMCell."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_size: int, enc_hidden: int, attention_module: nn.Module, num_layers: int = 2):
        super().__init__()
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        self.attention = attention_module

        self.cells = nn.ModuleList([
            nn.LSTMCell(emb_dim + enc_hidden if l == 0 else hidden_size, hidden_size)
            for l in range(num_layers)
        ])

        self.out = nn.Linear(hidden_size + enc_hidden, vocab_size)

    def forward(self, tok: torch.Tensor, states: list, enc_outputs: torch.Tensor, mask: torch.Tensor = None):
        x = self.embedding(tok)

        context, weights = self.attention(states[-1][0], enc_outputs, mask)

        inp = torch.cat([x, context], dim=1)

        new_states = []

        for l, cell in enumerate(self.cells):
            h, c = states[l]

            h, c = cell(inp, (h, c))

            inp = h

            new_states.append((h, c))

        logits = self.out(torch.cat([new_states[-1][0], context], dim=1))
        return (logits, new_states, weights)

class NativeAttnGRUDecoderStep(nn.Module):
    """Step-wise attention decoder using nn.GRUCell."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_size: int, enc_hidden: int, attention_module: nn.Module, num_layers: int = 2):
        super().__init__()
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        self.attention = attention_module

        self.cells = nn.ModuleList([
            nn.GRUCell(emb_dim + enc_hidden if l == 0 else hidden_size, hidden_size)
            for l in range(num_layers)
        ])

        self.out = nn.Linear(hidden_size + enc_hidden, vocab_size)

    def forward(self, tok: torch.Tensor, hidden_states: list, enc_outputs: torch.Tensor, mask: torch.Tensor = None):
        x = self.embedding(tok)

        context, weights = self.attention(hidden_states[-1], enc_outputs, mask)

        inp = torch.cat([x, context], dim=1)

        new_states = []

        for l, cell in enumerate(self.cells):
            h = hidden_states[l]

            h = cell(inp, h)

            inp = h

            new_states.append(h)

        logits = self.out(torch.cat([new_states[-1], context], dim=1))
        return (logits, new_states, weights)

class NativeSeq2Seq(nn.Module):
    """Teacher-forced Seq2Seq wrapper around native (nn.*) encoder / step decoder."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module, num_layers: int = 2, is_lstm: bool = False):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.num_layers = num_layers
        self.is_lstm = is_lstm

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor, teacher_forcing_ratio: float = 0.7):
        """Returns logits for every decoder step: [batch_size, tgt_len, tgt_vocab]."""
        _, dec_h0 = self.encoder(src)
        # dec_h0 is either a tensor (RNN/GRU) or the (h, c) tuple produced by the LSTM encoder.
        hidden_states = [dec_h0] * self.num_layers
        batch_size, tgt_len = tgt_in.shape
        inp_tok = tgt_in[:, 0]
        step_logits = []

        for t in range(tgt_len):
            logits, hidden_states = self.decoder(inp_tok, hidden_states)
            step_logits.append(logits)
            if t + 1 < tgt_len:
                # Eval mode always teacher-forces so validation loss stays comparable.
                use_tf = (not self.training) or (random.random() < teacher_forcing_ratio)
                inp_tok = tgt_in[:, t + 1] if use_tf else logits.argmax(dim=-1)

        return torch.stack(step_logits, dim=1)

    @torch.no_grad()
    def greedy_decode(self, src_tensor: torch.Tensor, max_len: int = MAX_LEN_HI):
        """Autoregressive greedy decoding; returns token IDs [batch_size, <= max_len]."""
        self.eval()
        src_tensor = src_tensor.to(DEVICE)
        _, dec_h0 = self.encoder(src_tensor)
        hidden_states = [dec_h0] * self.num_layers
        inp_tok = torch.full((src_tensor.size(0),), stoi_hi[SOS], dtype=torch.long, device=DEVICE)

        out_tokens = []
        for _ in range(max_len):
            logits, hidden_states = self.decoder(inp_tok, hidden_states)
            inp_tok = logits.argmax(dim=-1)
            out_tokens.append(inp_tok.cpu())

        return torch.stack(out_tokens, dim=1)

class NativeSeq2SeqAttn(nn.Module):
    """Teacher-forced Seq2Seq wrapper around a native encoder + attention step decoder."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module, num_layers: int = 2):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.num_layers = num_layers

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor, teacher_forcing_ratio: float = 0.7, return_attn: bool = False):
        enc_outputs, dec_h0 = self.encoder(src)
        mask = (src != stoi_en[PAD]).float()
        batch_size, tgt_len = tgt_in.shape
        hidden_states = [dec_h0] * self.num_layers
        inp_tok = tgt_in[:, 0]
        logits_seq, attn_seq = [], []

        for t in range(tgt_len):
            logits, hidden_states, weights = self.decoder(inp_tok, hidden_states, enc_outputs, mask)
            logits_seq.append(logits)
            attn_seq.append(weights)
            if t + 1 < tgt_len:
                use_tf = (not self.training) or (random.random() < teacher_forcing_ratio)
                inp_tok = tgt_in[:, t + 1] if use_tf else logits.argmax(dim=-1)

        out = torch.stack(logits_seq, dim=1)
        if return_attn:
            return (out, torch.stack(attn_seq, dim=1))
        return out

    @torch.no_grad()
    def greedy_decode(self, src_tensor: torch.Tensor, max_len: int = MAX_LEN_HI):
        """Autoregressive greedy decoding; returns (token IDs, attention weights)."""
        self.eval()
        src_tensor = src_tensor.to(DEVICE)
        enc_outputs, dec_h0 = self.encoder(src_tensor)
        mask = (src_tensor != stoi_en[PAD]).float()
        hidden_states = [dec_h0] * self.num_layers
        inp_tok = torch.full((src_tensor.size(0),), stoi_hi[SOS], dtype=torch.long, device=DEVICE)

        out_tokens, out_attn = [], []
        for _ in range(max_len):
            logits, hidden_states, weights = self.decoder(inp_tok, hidden_states, enc_outputs, mask)
            inp_tok = logits.argmax(dim=-1)
            out_tokens.append(inp_tok.cpu())
            out_attn.append(weights.cpu())

        return (torch.stack(out_tokens, dim=1), torch.stack(out_attn, dim=1))
