"""
Custom torch layers.
"""

from __future__ import annotations

__all__ = [
    "PreprocessGlobal",
    "TrainingFeatures",
]

import inspect

import awkward as ak
import numpy as np
import torch

from hbtml._types import Any, Collection, Final
from hbtml.data import TrainingClass
from hbtml.layers import Standardizer
from hbtml.samplers import MultiSampler
from hbtml.util import DotDict


class TrainingFeatures:
    """
    Connection between raw event data (awkward arrays) and freatures (dictionary of tensors).

    Conceptually, this class showcases what model users need to provide to the model in terms of input features.
    """

    # object type codes, 0 is reserved for missing objects
    obj_types: Final = DotDict(e=1, mu=2, tau=3, bjet=4, jet=5, met=6, nu=7)

    # expected (n_electrons, n_muons) of selected leptons per channel id
    channel_leptons: Final = {1: (1, 0), 2: (0, 1), 3: (0, 0)}

    # medium working point of btagUParTAK4B (2024)
    btag_wp_medium: Final = 0.1272

    # version of the feature computation, part of the cache key, to be increased whenever features change
    cache_version: Final = 2

    class LeptonLayout:
        PT: Final = 0
        ETA: Final = 1
        PHI: Final = 2
        MASS: Final = 3
        E: Final = 4
        PX: Final = 5
        PY: Final = 6
        PZ: Final = 7
        CHARGE: Final = 8
        DXY: Final = 9
        DXYERR: Final = 10  # e/mu only
        DZ: Final = 11
        DZERR: Final = 12  # e/mu only
        DECAY_MODE: Final = 13  # tau only
        ID_VS_E: Final = 14  # tau only
        ID_VS_MU: Final = 15  # tau only
        ID_VS_JET: Final = 16  # tau only
        TYPE: Final = 17
        FEATS: Final = 18
        N: Final = 2

    class JetLayout:
        PT: Final = 0
        ETA: Final = 1
        PHI: Final = 2
        MASS: Final = 3
        E: Final = 4
        PX: Final = 5
        PY: Final = 6
        PZ: Final = 7
        BTAG: Final = 8
        HHBTAG: Final = 9
        TYPE: Final = 10
        FEATS: Final = 11
        N: Final = 6

    class MetLayout:
        PT: Final = 0
        PHI: Final = 1
        PX: Final = 2
        PY: Final = 3
        COV_XX: Final = 4
        COV_XY: Final = 5
        COV_YY: Final = 6
        TYPE: Final = 7
        FEATS: Final = 8

    class NeutrinoLayout:
        PT: Final = 0
        ETA: Final = 1
        PHI: Final = 2
        MASS: Final = 3
        E: Final = 4
        PX: Final = 5
        PY: Final = 6
        PZ: Final = 7
        TYPE: Final = 8
        FEATS: Final = 9
        N: Final = 2

    # total number of flat object features
    OBJECT_FEATS: Final = (
        LeptonLayout.N * LeptonLayout.FEATS +
        JetLayout.N * JetLayout.FEATS +
        MetLayout.FEATS +
        NeutrinoLayout.N * NeutrinoLayout.FEATS
    )

    @classmethod
    def unpack_objects(cls, objects: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Splits flat objects (..., 128) into views of leptons (..., 2, 18), jets (..., 6, 11), met (..., 8) and
        neutrinos (..., 2, 9).
        """
        L, J, M, V = cls.LeptonLayout, cls.JetLayout, cls.MetLayout, cls.NeutrinoLayout
        offset = 0
        leps = objects[..., offset:(offset := offset + L.N * L.FEATS)].unflatten(-1, (L.N, L.FEATS))
        jets = objects[..., offset:(offset := offset + J.N * J.FEATS)].unflatten(-1, (J.N, J.FEATS))
        met = objects[..., offset:(offset := offset + M.FEATS)]
        nus = objects[..., offset:offset + V.N * V.FEATS].unflatten(-1, (V.N, V.FEATS))
        return leps, jets, met, nus

    def branches(self) -> set[str]:
        return (
            {"channel_id", "event_weight"} |
            {f"PuppiMET.{var}" for var in ("pt", "phi", "covXX", "covXY", "covYY")} |
            {f"{obj}.{var}" for obj in ("Electron", "Muon", "Tau") for var in ("pt", "eta", "phi", "mass", "charge")} |
            {f"{obj}.{var}" for obj in ("Electron", "Muon") for var in ("dxy", "dxyErr", "dz", "dzErr")} |
            {f"Tau.{var}" for var in ("dxy", "dz", "decayMode")} |
            {f"Tau.idDeepTau2018v2p5VS{v}" for v in ("e", "mu", "jet")} |
            {f"Jet.{var}" for var in ("pt", "eta", "phi", "mass", "btagUParTAK4B", "hhbtag")} |
            {f"reg_dnn_moe_nu{i}_p{c}" for i in (1, 2) for c in "xyz"}
        )

    def event_weights(self, events: ak.Array) -> np.ndarray:
        """
        Returns the event weights, already including the normalization (no `Process.compute_event_weight` needed).
        """
        return np.asarray(abs(events.event_weight), dtype=np.float32)

    def features(self, events: ak.Array) -> dict[str, torch.Tensor]:
        features = {}
        L, J, M, V = self.LeptonLayout, self.JetLayout, self.MetLayout, self.NeutrinoLayout
        T = self.obj_types

        # sanity checks before feature computation
        channel = np.asarray(events.channel_id, dtype=np.int64)
        if (n_bad := np.count_nonzero(~np.isin(channel, list(self.channel_leptons)))):
            raise ValueError(f"{n_bad} of {len(events)} events have unknown channel ids")
        n_e, n_mu, n_tau = (np.asarray(ak.num(events[obj].pt, axis=1)) for obj in ("Electron", "Muon", "Tau"))
        exp_e, exp_mu = (np.vectorize(lambda c, i=i: self.channel_leptons[c][i])(channel) for i in range(2))
        if (n_bad := np.count_nonzero((n_e != exp_e) | (n_mu != exp_mu) | (n_e + n_mu + n_tau < L.N))):
            raise ValueError(f"{n_bad} of {len(events)} events have unexpected lepton multiplicities")
        if (n_bad := np.count_nonzero(np.asarray(ak.num(events.Jet.pt, axis=1)) < 2)):
            raise ValueError(f"{n_bad} of {len(events)} events have fewer than two jets")

        # helper to convert ak to np arrays
        def _to_numpy(array: ak.Array, dtype: type[np.generic] = np.float64, fill: float = np.nan) -> np.ndarray:
            return np.asarray(ak.fill_none(array, fill), dtype=dtype)

        # helper to convert object kinematics to cartesian coordinates
        def _cartesian(pt: np.ndarray, eta: np.ndarray, phi: np.ndarray, mass: np.ndarray) -> list[np.ndarray]:
            return [np.sqrt((pt * np.cosh(eta))**2 + mass**2), pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)]

        # object four vector features (N, 128):
        # - lep1-2: pt, eta, phi, mass, e, px, py, pz, charge, dxy, dxyErr, dz, dzErr, decayMode, idVSe, idVSmu,
        #           idVSjet, type (nan where not applicable)
        # - jet1-6: pt, eta, phi, mass, e, px, py, pz, btag, hhbtag, type (nan-padded for missing jets)
        # - met   : pt, phi, px, py, covXX, covXY, covYY, type
        # - nu1-2 : pt, eta, phi, mass (0), e, px, py, pz, type (regressed, nu_i belonging to lep_i)

        # leptons: e/mu first, then taus in stored (selection) order, the first two being the selected ones; in the
        # tautau channel, the two taus are ordered by pt
        def lep_values(var: str) -> np.ndarray:
            parts = [
                events[obj][var] if var in events[obj].fields else ak.full_like(events[obj].pt, np.nan, dtype=float)
                for obj in ("Electron", "Muon", "Tau")
            ]
            return _to_numpy(ak.concatenate(parts, axis=1)[:, :L.N])

        lep_types = np.where(np.arange(L.N) < (n_e + n_mu)[:, None], np.where(n_e[:, None] > 0, T.e, T.mu), T.tau)
        lep_pt = lep_values("pt")
        swap = (lep_types == T.tau).all(axis=1) & (lep_pt[:, 1] > lep_pt[:, 0])

        def order_leps(values: np.ndarray) -> np.ndarray:
            return np.where(swap[:, None], values[:, ::-1], values)

        leps = [
            *(leps_kin := [order_leps(lep_values(var)) for var in ("pt", "eta", "phi", "mass")]),
            *_cartesian(*leps_kin),
            *(
                order_leps(lep_values(var))
                for var in (
                    "charge",
                    "dxy",
                    "dxyErr",
                    "dz",
                    "dzErr",
                    "decayMode",
                    "idDeepTau2018v2p5VSe",
                    "idDeepTau2018v2p5VSmu",
                    "idDeepTau2018v2p5VSjet",
                )
            ),
            order_leps(lep_types.astype(np.float64)),
        ]
        assert len(leps) == L.FEATS

        # jets: ordered by hhbtag score (pt for ties), types by btag score (medium wp)
        pt_order = ak.argsort(events.Jet.pt, axis=1, ascending=False, stable=True)
        jet_order = pt_order[ak.argsort(-events.Jet.hhbtag[pt_order], axis=1, stable=True)]

        def jet_values(var: str) -> np.ndarray:
            return _to_numpy(ak.pad_none(events.Jet[var][jet_order], J.N, axis=1, clip=True))

        jets = [
            *(jet_kin := [jet_values(var) for var in ("pt", "eta", "phi", "mass")]),
            *_cartesian(*jet_kin),
            (jet_btag := jet_values("btagUParTAK4B")),
            jet_values("hhbtag"),
            np.where(np.isnan(jet_kin[0]), np.nan, np.where(jet_btag >= self.btag_wp_medium, T.bjet, T.jet)),
        ]
        assert len(jets) == J.FEATS

        # met
        met_pt, met_phi = _to_numpy(events.PuppiMET.pt), _to_numpy(events.PuppiMET.phi)
        met = [
            met_pt,
            met_phi,
            met_pt * np.cos(met_phi),
            met_pt * np.sin(met_phi),
            *(_to_numpy(events.PuppiMET[var]) for var in ("covXX", "covXY", "covYY")),
            np.full_like(met_pt, T.met),
        ]
        assert len(met) == M.FEATS

        # regressed neutrinos, treated as massless, and swapped along with the leptons
        nu_px, nu_py, nu_pz = (
            order_leps(np.stack([_to_numpy(events[f"reg_dnn_moe_nu{i}_p{c}"]) for i in (1, 2)], axis=1))
            for c in "xyz"
        )
        nu_pt = np.sqrt(nu_px**2 + nu_py**2)
        nus = [
            nu_pt,
            np.arcsinh(nu_pz / np.maximum(nu_pt, 1e-6)),
            np.arctan2(nu_py, nu_px),
            np.zeros_like(nu_pt),
            np.sqrt(nu_pt**2 + nu_pz**2),
            nu_px,
            nu_py,
            nu_pz,
            np.full_like(nu_pt, T.nu),
        ]
        assert len(nus) == V.FEATS

        # combine all
        features["objects"] = torch.from_numpy(np.concatenate([
            np.stack(leps, axis=-1).reshape(len(events), -1),
            np.stack(jets, axis=-1).reshape(len(events), -1),
            np.stack(met, axis=-1),
            np.stack(nus, axis=-1).reshape(len(events), -1),
        ], axis=1).astype(np.float32))

        # global categorical features (N, 1):
        # - channel
        features["global_cat"] = torch.from_numpy(channel)[:, None]

        return features

    def meta(self) -> dict[str, Any]:
        return {
            "global_cat_values": [
                [1, 2, 3],  # channels
            ],
        }


class PreprocessGlobal(torch.nn.Module):
    """
    Opinionated preprocessing raw object qunatities from ``TrainingFeatures`` to global features.
    """

    def __init__(self, center: torch.Tensor | None = None, scale: torch.Tensor | None = None) -> None:
        super().__init__()

        # global continuous feature standardization
        self.standardizer = Standardizer(size=self.n_out, center=center, scale=scale)

    @property
    def n_out(self) -> int:
        # number of continuous features
        return 31

    @property
    def embedding_values(self) -> list[list[int]]:
        return [
            # disabled for now
            # [-1, 1],  # charge setting of lep1
            # [-1, 1],  # charge setting of lep2
        ]

    def standardize(
        self,
        training_classes: Collection[TrainingClass],
        sampler: MultiSampler,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        def values_func(event_data):
            return self.forward(
                event_data.inputs["objects"],
                standardize=False,
                missing_value=float("nan"),
                eager=True,
            )[0]

        def update_func(values, weights):
            return values, weights

        self.standardizer.measure(
            training_classes,
            sampler,
            values_func,
            update_func,
            device=device,
            generator=generator,
        )

    def forward(
        self,
        objects: torch.Tensor,
        standardize: bool = True,
        missing_value: float = 0.0,
        eager: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        fn = inspect.unwrap(self._forward) if eager else self._forward
        return fn(
            objects,
            self.standardizer.center,
            self.standardizer.scale,
            standardize,
            torch.tensor(missing_value).to(objects.device),
        )

    @staticmethod
    @torch.compile(dynamic=True)
    def _forward(
        objects: torch.Tensor,
        center: torch.Tensor,
        scale: torch.Tensor,
        standardize: bool,
        missing_value: torch.Tensor,  # scalar
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        eps = 1e-6
        h_mass = 125.0
        TF = TrainingFeatures
        L, J, M, V = TF.LeptonLayout, TF.JetLayout, TF.MetLayout, TF.NeutrinoLayout

        # unpack (N,128) objects, see TrainingFeatures.features
        leps, jets, met, nus = TF.unpack_objects(objects)
        met_pt, met_phi = met[:, M.PT], met[:, M.PHI]

        # pt, eta, phi and mass of a four-vector (N,4) with components e, px, py, pz
        def kin(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            pt = torch.sqrt(v[:, 1]**2 + v[:, 2]**2)
            z = v[:, 3] / pt.clamp_min(eps)
            eta = torch.sign(z) * torch.log(z.abs() + torch.sqrt(z**2 + 1))
            phi = torch.atan2(v[:, 2], v[:, 1])
            mass = torch.sqrt((v[:, 0]**2 - (v[:, 1:]**2).sum(dim=1)).clamp_min(0.0))
            return pt, eta, phi, mass

        def wrap(dphi: torch.Tensor) -> torch.Tensor:
            return (dphi + torch.pi) % (2 * torch.pi) - torch.pi

        # delta r of two (eta, phi) pairs
        def dr(a: tuple[torch.Tensor, torch.Tensor], b: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            return torch.sqrt((a[0] - b[0])**2 + wrap(a[1] - b[1])**2)

        def log(x: torch.Tensor) -> torch.Tensor:
            return torch.log(x.clamp_min(1e-3))

        def log1p(x: torch.Tensor) -> torch.Tensor:
            return torch.log1p(x.clamp_min(1e-3))

        # (eta, phi) of leptons and b-jets (first two jet slots, nan if missing)
        l1, l2 = ((leps[:, i, L.ETA], leps[:, i, L.PHI]) for i in range(2))
        b1, b2 = ((jets[:, i, J.ETA], jets[:, i, J.PHI]) for i in range(2))

        # composite systems ll, bb and bbll from the (N, 4) four-vectors e, px, py, pz
        ll = leps[:, 0, L.E:L.PZ + 1] + leps[:, 1, L.E:L.PZ + 1]
        bb = jets[:, 0, J.E:J.PZ + 1] + jets[:, 1, J.E:J.PZ + 1]
        bbll = bb + ll
        ll_pt, ll_eta, ll_phi, ll_mass = kin(ll)
        bb_pt, bb_eta, bb_phi, bb_mass = kin(bb)
        bbll_pt, bbll_eta, _, bbll_mass = kin(bbll)

        # cosine of the angle between bb and ll
        p_bb, p_ll = bb[:, 1:], ll[:, 1:]
        cos_bbll = (p_bb * p_ll).sum(dim=1) / ((p_bb**2).sum(dim=1) * (p_ll**2).sum(dim=1)).sqrt().clamp_min(eps)

        # taus from leptons and regressed neutrinos, the di-tau system and the full hh system
        tau1, tau2 = (leps[:, i, L.E:L.PZ + 1] + nus[:, i, V.E:V.PZ + 1] for i in range(2))
        tt = tau1 + tau2
        hh = bb + tt
        tt_pt, tt_eta, tt_phi, tt_mass = kin(tt)
        hh_pt, _, _, hh_mass = kin(hh)

        # reduced hh mass, removing the resolution effects of both higgs mass reconstructions
        hh_mass_red = hh_mass - (bb_mass - h_mass) - (tt_mass - h_mass)

        # visible energy fractions of the taus
        x1, x2 = (leps[:, i, L.E] / tau[:, 0].clamp_min(eps) for i, tau in enumerate((tau1, tau2)))

        # |cos theta*| of the tautau system in the hh rest frame w.r.t. the beam axis
        beta = hh[:, 1:] / hh[:, :1].clamp_min(eps)
        beta2 = (beta**2).sum(dim=1).clamp(eps, 1 - eps)
        gamma = 1 / torch.sqrt(1 - beta2)
        beta_p = (beta * tt[:, 1:]).sum(dim=1)
        p_tt_rest = tt[:, 1:] + ((gamma - 1) * beta_p / beta2 - gamma * tt[:, 0])[:, None] * beta
        cos_theta_star = (p_tt_rest[:, 2] / p_tt_rest.norm(dim=1).clamp_min(eps)).abs()

        # transverse mass of l1 and met, using 1 - cos(x) = 2 sin^2(x / 2) for stability at small angles
        mt_l1met = 2 * torch.sqrt(leps[:, 0, L.PT] * met_pt) * torch.sin(wrap(l1[1] - met_phi) / 2).abs()

        # jet counts and ht from jet slots, with missing jets being nan
        jet_pt = jets[:, :, J.PT]
        jet_exists = ~jet_pt.isnan()
        ht = jet_pt.where(jet_exists, 0.0).sum(dim=1)
        n_jets = jet_exists.sum(dim=1).to(objects.dtype)
        n_btags = (jet_exists & (jets[:, :, J.BTAG] >= TF.btag_wp_medium)).sum(dim=1).to(objects.dtype)

        # features in the order of the "global_cont" feature set, (N,31)
        global_cont = torch.stack([
            log(met_pt),
            log(ht),
            log(bb_mass),
            log(bb_pt),
            dr(b1, b2),
            log(ll_mass),
            dr(l1, l2),
            log(ll_pt),
            bb_eta - ll_eta,
            dr((bb_eta, bb_phi), (ll_eta, ll_phi)),
            cos_bbll,
            log(bbll_mass),
            log(bbll_pt),
            bbll_eta,
            wrap(ll_phi - met_phi),
            log1p(mt_l1met),
            dr(l1, b1),
            dr(l1, b2),
            dr(l2, b1),
            dr(l2, b2),
            n_jets,
            n_btags,
            log(tt_mass),
            log(tt_pt),
            dr((bb_eta, bb_phi), (tt_eta, tt_phi)),
            log(hh_mass),
            log(hh_mass_red),
            log(hh_pt),
            cos_theta_star,
            x1,
            x2,
        ], dim=1)

        # finally, apply standardization to the object features
        if standardize:
            global_cont = (global_cont - center) / scale

        # fill features that are nan due to missing objects
        global_cont = global_cont.where(~global_cont.isnan(), missing_value)

        # object categorical features
        # disabled for now
        # object_cat = leps[:, :, L.CHARGE].to(torch.int32)
        object_cat = None

        return global_cont, object_cat
