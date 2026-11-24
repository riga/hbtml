"""
Registered process and channel definitions.
"""

from __future__ import annotations

__all__: list[str] = []

from hbtml.processes.base import Channel, Process

#
# processes
#

# from https://twiki.cern.ch/twiki/bin/view/LHCPhysics/LHCHWGHHLegacyRecommendations?rev=1
hh_br_bbtt = 0.073056256
hh_xs = lambda kl: 0.001 * (75.7617 - 53.2855 * kl + 11.6126 * kl**2)
hh_xs_bbtt = lambda kl: hh_xs(kl) * hh_br_bbtt

# from measurements in inclusive dy_tautau sample
dy_br_nj = lambda nj: {0: 0.663, 1: 0.210, 2: 0.127}[nj]
dy_xsec_nj = lambda nj: 2094.2 * dy_br_nj(nj)
dy_ee_label = r"DY$\,\rightarrow ee$"
dy_mumu_label = r"DY$\,\rightarrow \mu\mu$"
dy_tautau_label = r"DY$\,\rightarrow \tau\tau$"

# register leaf processes
Process.new(name="hh_kl0", label=r"HH ($\kappa_\lambda=0$)", color="#6a1b9a", xsec=hh_xs_bbtt(0), signal=True)
Process.new(name="hh_kl1", label=r"HH ($\kappa_\lambda=1$)", color="#bd1f01", xsec=hh_xs_bbtt(1), signal=True)
Process.new(name="hh_kl2p45", label=r"HH ($\kappa_\lambda=2.45$)", color="#e7298a", xsec=hh_xs_bbtt(2.45), signal=True)
Process.new(name="hh_kl5", label=r"HH ($\kappa_\lambda=5$)", color="#94a4a2", xsec=hh_xs_bbtt(5), signal=True)
Process.new(name="hh_klm1", label=r"HH ($\kappa_\lambda=-1$)", color="#009988", xsec=hh_xs_bbtt(-1), signal=True)
Process.new(name="hh_kl3", label=r"HH ($\kappa_\lambda=3$)", color="#a96b59", xsec=hh_xs_bbtt(3), signal=True)
Process.new(name="tt_sl", label=r"$t\bar{t}$ (SL)", color="#ff7a0e", xsec=405.8)
Process.new(name="tt_dl", label=r"$t\bar{t}$ (DL)", color="#ffa90e", xsec=98.10)
Process.new(name="tt_fh", label=r"$t\bar{t}$ (FH)", color="#ffd166", xsec=419.7)
Process.new(name="tth_bb", label=r"$t\bar{t}H$ ($b\bar{b}$)", color="#92dadd", xsec=0.332)
Process.new(name="tth_nonbb", label=r"$t\bar{t}H$ (non $b\bar{b}$)", color="#206700", xsec=0.238)
Process.new(name="dy_ee_0j", label=f"{dy_ee_label} (0j)", color="#8fc2ef", xsec=dy_xsec_nj(0))
Process.new(name="dy_ee_1j", label=f"{dy_ee_label} (1j)", color="#011c87", xsec=dy_xsec_nj(1))
Process.new(name="dy_ee_2j", label=f"{dy_ee_label} (2j)", color="#3f90da", xsec=dy_xsec_nj(2))
Process.new(name="dy_mumu_0j", label=f"{dy_mumu_label} (0j)", color="#8fc2ef", xsec=dy_xsec_nj(0))
Process.new(name="dy_mumu_1j", label=f"{dy_mumu_label} (1j)", color="#011c87", xsec=dy_xsec_nj(1))
Process.new(name="dy_mumu_2j", label=f"{dy_mumu_label} (2j)", color="#3f90da", xsec=dy_xsec_nj(2))
Process.new(name="dy_tautau_0j", label=f"{dy_tautau_label} (0j)", color="#8fc2ef", xsec=dy_xsec_nj(0))
Process.new(name="dy_tautau_1j", label=f"{dy_tautau_label} (1j)", color="#011c87", xsec=dy_xsec_nj(1))
Process.new(name="dy_tautau_2j", label=f"{dy_tautau_label} (2j)", color="#3f90da", xsec=dy_xsec_nj(2))

# # register parent processes (potentially with subset of possible children)
# _children = lambda *names: list(map(Process.get, names))
# Process.new(name="tt", label=r"$t\bar{t}$", color="#ffa90e", children=_children("tt_sl", "tt_dl"))
# Process.new(name="dy_tautau", label=dy_tt_label, color="#3f90da", children=_children("dy_tautau_1j", "dy_tautau_2j"))
# Process.new(name="tth", label=r"$t\bar{t}H$", color="#206700", children=_children("tth_bb", "tth_nonbb"))

# Process.new(name="hh_hbt", label="HH", color="#0000", children=_children(
#     "hh_kl1", "hh_kl0", "hh_kl5",
# ))
# Process.new(name="tt_hbt", label=r"$t\bar{t}$", color="#000000", children=_children(
#     "tt_sl", "tt_dl", "tt_fh",
# ))
# dy_label = "DY"
# dy_ee_label = r"DY$\,\rightarrow ee$"
# dy_mumu_label = r"DY$\,\rightarrow \mu\mu$"
# Process.new(name="dy_ee_0j", label=f"{dy_ee_label} (0j)", color="#000000", xsec=dy_xsec_nj(0))
# Process.new(name="dy_ee_1j", label=f"{dy_ee_label} (1j)", color="#000000", xsec=dy_xsec_nj(1))
# Process.new(name="dy_ee_2j", label=f"{dy_ee_label} (2j)", color="#000000", xsec=dy_xsec_nj(2))
# # Process.new(name="dy_mumu_0j", label=f"{dy_mumu_label} (0j)", color="#000000", xsec=dy_xsec_nj(0))  # none selected
# Process.new(name="dy_mumu_1j", label=f"{dy_mumu_label} (1j)", color="#000000", xsec=dy_xsec_nj(1))
# Process.new(name="dy_mumu_2j", label=f"{dy_mumu_label} (2j)", color="#000000", xsec=dy_xsec_nj(2))
# Process.new(name="dy_hbt", label="DY", color="#000000", children=_children(
#     "dy_ee_0j", "dy_ee_1j", "dy_ee_2j",
#     "dy_mumu_1j", "dy_mumu_2j",
#     "dy_tautau_0j", "dy_tautau_1j", "dy_tautau_2j",
# ))


#
# channels
#

# register channels
Channel.new(name="etau", id=1, label=r"$e\tau_h$")
Channel.new(name="mutau", id=2, label=r"$\mu\tau_h$")
Channel.new(name="tautau", id=3, label=r"$\tau_h\tau_h$")
