import random

import torch
import torchquantum as tq
import numpy as np
import matplotlib.pyplot as plt

from typing import Union, List
from collections import Counter, OrderedDict
from torchquantum.macro import C_DTYPE
from torchquantum.densityfunc import mat_dict


def expval(density, mat_name, wires, n_wires):
    if isinstance(wires, int):
        wires = [wires]
    if not isinstance(density, torch.Tensor):
        density = density.matrices
    mat = mat_dict[mat_name]
    device_wires = wires
    n_qubit = int((density.dim() - 1) / 2)
    mat = mat.type(C_DTYPE).to(density.device)

    """
    Compute rho*U^\dagger
    """
    devices_dims = [w + 1 + n_qubit for w in device_wires]
    permute_to = list(range(density.dim()))
    for d in sorted(devices_dims, reverse=True):
        del permute_to[d]
    permute_to = permute_to + devices_dims
    permute_back = list(np.argsort(permute_to))
    original_shape = density.shape
    permuted = density.permute(permute_to).reshape(
            [original_shape[0], -1, mat.shape[-1]])
    if len(mat.shape) > 2:
        # both matrix and state are in batch mode
        # matdag is the dagger of mat
        # matdag = torch.conj(mat.permute([0, 2, 1]))
        new_density = permuted.bmm(mat)
    else:
        # matrix no batch, state in batch mode
        # matdag = torch.conj(mat.permute([1, 0]))
        bsz = permuted.shape[0]
        expand_shape = [bsz] + list(mat.shape)
        new_density = permuted.bmm(mat.expand(expand_shape))
    new_density = new_density.view(original_shape).permute(permute_back)
    # new_density_trace = torch.vmap(torch.trace)(new_density) this requires experimental version, maybe not a good idea
    new_density_trace = torch.einsum('bii->b', new_density.reshape(density.shape[0], 2 ** n_wires,
                                                                   2 ** n_wires))

    # .clone().detach().requires_grad_(True)
    return new_density_trace


class MeasureAll(tq.QuantumModule):
    def __init__(self, obs, n_wires):
        super().__init__()
        self.obs = obs
        self.n_wires = n_wires

    def forward(self, q_device):
        self.q_device = q_device
        expvals = []
        for wire in range(self.n_wires):
            expvals.append(expval(q_device, self.obs, wire, self.n_wires))

        return torch.stack(expvals, dim=-1)


class Measure(tq.QuantumModule):
    def __init__(self, obs, wires, n_wires):
        super().__init__()
        self.obs = obs
        self.wires = wires
        self.n_wires = n_wires

    def forward(self, q_device):
        self.q_device = q_device
        return expval(q_device, self.obs, self.wires, self.n_wires)
        # return expval(q_device.matrices, list(range(q_device.n_wires)), [self.obs()] *
        #            q_device.n_wires)

        # if self.v_c_reg_mapping is not None:
        #     c2v_mapping = self.v_c_reg_mapping['c2v']
        #     """
        #     the measurement is not normal order, need permutation
        #     """
        #     perm = []
        #     for k in range(x.shape[-1]):
        #         if k in c2v_mapping.keys():
        #             perm.append(c2v_mapping[k])
        #     x = x[:, perm]
        #
        # if self.noise_model_tq is not None and \
        #         self.noise_model_tq.is_add_noise:
        #     return self.noise_model_tq.apply_readout_error(x)
        # else:
        # return x

    # def set_v_c_reg_mapping(self, mapping):
    #     self.v_c_reg_mapping = mapping


# class MeasureMultipleTimes(tq.QuantumModule):
#     """
#     obs list:
#     list of dict: example
#     [{'wires': [0, 2, 3, 1], 'observables': ['x', 'y', 'z', 'i']
#     },
#     {'wires': [0, 2, 3, 1], 'observables': ['x', 'y', 'z', 'i']
#     },
#     ]
#     """
#     def __init__(self, obs_list, v_c_reg_mapping=None):
#         super().__init__()
#         self.obs_list = obs_list
#         self.v_c_reg_mapping = v_c_reg_mapping
#
#     def forward(self, q_device: tq.QuantumDevice):
#         self.q_device = q_device
#         res_all = []
#
#         for layer in self.obs_list:
#             # create a new q device for each time of measurement
#             q_device_new = tq.QuantumDevice(n_wires=q_device.n_wires)
#             q_device_new.clone_states(existing_states=q_device.states)
#             q_device_new.state = q_device.state
#
#             observables = []
#             for wire in range(q_device.n_wires):
#                 observables.append(tq.I())
#
#             for wire, observable in zip(layer['wires'], layer['observables']):
#                 observables[wire] = tq.op_name_dict[observable]()
#
#             res = expval(q_device_new, wires=list(range(q_device.n_wires)),
#                          observables=observables)
#
#             if self.v_c_reg_mapping is not None:
#                 c2v_mapping = self.v_c_reg_mapping['c2v']
#                 """
#                 the measurement is not normal order, need permutation
#                 """
#                 perm = []
#                 for k in range(res.shape[-1]):
#                     if k in c2v_mapping.keys():
#                         perm.append(c2v_mapping[k])
#                 res = res[:, perm]
#             res_all.append(res)
#
#         return torch.cat(res_all)
#
#     def set_v_c_reg_mapping(self, mapping):
#         self.v_c_reg_mapping = mapping


# class MeasureMultiPauliSum(tq.QuantumModule):
#     """
#     similar to qiskit.opflow PauliSumOp
#     obs list:
#     list of dict: example
#     [{'wires': [0, 2, 3, 1],
#     'observables': ['x', 'y', 'z', 'i'],
#     'coefficient': [1, 0.5, 0.4, 0.3]
#     },
#     {'wires': [0, 2, 3, 1],
#     'observables': ['x', 'y', 'z', 'i'],
#     'coefficient': [1, 0.5, 0.4, 0.3]
#     },
#     ]
#     """
#     def __init__(self, obs_list, v_c_reg_mapping=None):
#         super().__init__()
#         self.obs_list = obs_list
#         self.v_c_reg_mapping = v_c_reg_mapping
#         self.measure_multiple_times = MeasureMultipleTimes(
#             obs_list=obs_list,
#             v_c_reg_mapping=v_c_reg_mapping
#         )
#
#     def forward(self, q_device: tq.QuantumDevice):
#         res_all = self.measure_multiple_times(q_device)
#
#         return res_all.sum(-1)
#
#
# def gen_bitstrings(n_wires):
#     return ['{:0{}b}'.format(k, n_wires) for k in range(2**n_wires)]
#
#
# def measure(q_state, n_shots=1024, draw_id=None):
#     """Measure the target state and obtain classical bitstream distribution
#
#     Args:
#         q_state: input tq.QuantumState
#         n_shots: number of simulated shots
#         draw_id: which state to draw
#
#     Returns:
#         distribution of bitstrings
#
#     """
#     bitstring_candidates = gen_bitstrings(q_state.n_wires)
#
#     state_mag = q_state.get_states_1d().abs().detach().numpy()
#     distri_all = []
#
#     for state_mag_one in state_mag:
#         measured = random.choices(
#             population=bitstring_candidates,
#             weights=state_mag_one,
#             k=n_shots,
#         )
#         counter = Counter(measured)
#         counter.update({key: 0 for key in bitstring_candidates})
#         distri = dict(counter)
#         distri = OrderedDict(sorted(distri.items()))
#         distri_all.append(distri)
#
#     if draw_id is not None:
#         plt.bar(distri_all[draw_id].keys(), distri_all[draw_id].values())
#         plt.xticks(rotation='vertical')
#         plt.xlabel('bitstring [qubit0, qubit1, ..., qubitN]')
#         plt.title('distribution of measured bitstrings')
#         plt.show()
#     return distri_all
