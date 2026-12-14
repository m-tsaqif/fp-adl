"""Baseline RNN encoder-decoder (LSTM dan GRU) dengan exogenous, implementasi sendiri.

Rujukan: LSTM (Hochreiter & Schmidhuber, 1997), GRU (Cho et al., 2014), encoder-decoder seq2seq
(Sutskever et al., 2014), decoder multi-horizon langsung dengan output kuantil (MQ-RNN, Wen et al., 2017).
Tidak ada "kode resmi" untuk baseline ini; arsitekturnya dibuat standar dan sederhana.

Input sama dengan model usulan:
    * statis       : 7 atribut sistem + ID sistem (embedding) -> state awal encoder (setiap layer)
    * encoder      : per jam look-back: target (terstandar) + past exogenous + fitur waktu
    * decoder      : per jam horizon : ramalan GFS (future-known) + fitur waktu, dimulai dari state akhir
                     encoder. Decoder tidak autoregresif (tidak memakai prediksi sebelumnya sebagai input),
                     sehingga tidak ada exposure bias dan ke-24 jam diprediksi sekaligus.
    * output       : kuantil 0,025 / 0,5 / 0,975 (pinball loss), interval 95% lewat CQR seperti model usulan.
"""
from __future__ import annotations

import torch
import torch.nn as nn

import config as C
from pipelines.baselines.common import BaselineModel


class _RNNSeq2Seq(BaselineModel):
    point = False
    cell: type[nn.RNNBase] = nn.LSTM

    def __init__(self, L: int, T: int, arch: dict, y_mu: float, y_sd: float, n_past: int, n_future: int,
                 n_time: int, n_static: int, n_series: int, **_):
        super().__init__(y_mu, y_sd)
        H, nl, p = int(arch["hidden_size"]), int(arch["num_layers"]), float(arch["dropout"])
        emb = int(arch["series_emb_dim"])
        self.H, self.nl = H, nl
        self.is_lstm = self.cell is nn.LSTM
        self.series_emb = nn.Embedding(n_series, emb)
        nn.init.normal_(self.series_emb.weight, std=0.02)
        n_state = 2 if self.is_lstm else 1                       # LSTM: (h, c); GRU: h
        self.init_state = nn.Sequential(nn.Linear(n_static + emb, nl * H * n_state), nn.Tanh())
        rnn_drop = p if nl > 1 else 0.0
        self.encoder = self.cell(1 + n_past + n_time, H, nl, batch_first=True, dropout=rnn_drop)
        self.decoder = self.cell(n_future + n_time, H, nl, batch_first=True, dropout=rnn_drop)
        self.drop = nn.Dropout(p)
        self.head = nn.Linear(H, len(C.MODEL["quantiles"]))

    def _state0(self, b):
        s = self.init_state(torch.cat([b["psi"], self.series_emb(b["sid"])], dim=-1))   # [B, nl*H*k]
        s = s.view(s.shape[0], -1, self.nl, self.H).permute(1, 2, 0, 3).contiguous()    # [k, nl, B, H]
        return (s[0], s[1]) if self.is_lstm else s[0]

    def raw(self, b):
        enc_in = torch.cat([self.scale(b["x_y"]).unsqueeze(-1), b["x_e"], b["c_past"]], dim=-1)  # [B, L, .]
        dec_in = torch.cat([b["x_f"], b["c_fut"]], dim=-1)                                     # [B, T, .]
        _, state = self.encoder(enc_in, self._state0(b))
        out, _ = self.decoder(dec_in, state)                                                   # [B, T, H]
        q = self.head(self.drop(out))                                                          # [B, T, Q]
        return self.unscale(q), None


class LSTMAdapter(_RNNSeq2Seq):
    cell = nn.LSTM


class GRUAdapter(_RNNSeq2Seq):
    cell = nn.GRU
