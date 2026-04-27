import math
import imp
import torch
import torch.nn as nn
import numpy as np
import functools
import torchquantum.functional as tqf
import torchquantum.densityfunc as dfunc
import torchquantum as tq
import copy
from torchquantum.states import QuantumState
from torchquantum.macro import C_DTYPE, ABC, ABC_ARRAY, INV_SQRT2
from typing import Union, List, Iterable
from torchquantum.densityfunc import mat_dict

__all__ = ['DensityMatrix']


class DensityMatrix(nn.Module):

    def __init__(self, n_wires: int,
                 bsz: int = 1):
        """Init function for DensityMatrix class(Density Operator)
        Args:
            n_wires (int): how many qubits for the densityMatrix.
        """
        super().__init__()

        self.n_wires = n_wires
        """
        For example, when n_wires=3
        matrix[001110] denotes the index of |001><110|=|index1><index2|
        Set Initial value the density matrix of the pure state |00...00>
        """
        _matrix = torch.zeros(2 ** (2 * self.n_wires), dtype=C_DTYPE)
        _matrix[0] = 1 + 0j
        _matrix = torch.reshape(_matrix, [2] * (2 * self.n_wires))
        self.register_buffer('matrix', _matrix)

        self._bsz = bsz
        repeat_times = [bsz] + [1] * len(self.matrix.shape)
        self.matrices = self.matrix.repeat(*repeat_times).to(self.matrix.device)
        # self.register_buffer('density_matrices', self.matrices)
        # self.matrices = None

        """
        Remember whether or not a standard matrix on a given wire is contructed
        """
        self.construct = {}
        for key in tqf.func_name_dict.keys():
            self.construct[key] = [False] * n_wires

        """
        Store the constructed operator matrix
        """
        self.operator_matrix = {}
        for key in tqf.func_name_dict.keys():
            self.operator_matrix[key] = {}

        """
        Preserve the probability of all pure states. has the form [(p1,s1),(p2,s2),(p3,s3),...]        
              2**n 2**n 2**n
         Matrix  3 purestate 
        """
        self.state_list = []
        for i in range(0, bsz):
            self.state_list.append((1, QuantumState(n_wires)))

    def init_by_pure_state(self, purestate: QuantumState):
        """
        Initialize the value of density matrix by a pure state |psi> by rho=|psi><psi|
        """
        state = purestate.get_states_1d()
        if (len(state.shape)) > 1:
            bsz = state.shape[0]
        else:
            bsz = 1
        """
        Compute By outer product
        """
        _matrix = torch.zeros(bsz * 2 ** (2 * self.n_wires), dtype=C_DTYPE)
        _matrix = torch.reshape(_matrix, [bsz, 2 ** self.n_wires, 2 ** self.n_wires])
        for i in range(0, bsz):
            _matrix[i] = torch.outer(state[i], torch.conj(torch.transpose(state[i].view(1, -1), 1, 0)).squeeze())
        self.matrices = torch.reshape(_matrix, [bsz] + [2] * (2 * self.n_wires))
        return

    def vector(self):
        return torch.reshape(self.matrix, [2 ** (2 * self.n_wires)])

    def print_2d(self, index):
        """Print the matrix value of matrix[index]"""
        _matrix = torch.reshape(self.matrices[index], [2 ** self.n_wires] * 2)
        print(_matrix)

    def trace(self, index):
        """Return the trace of the DensityMatrix of matrix[index]"""
        return torch.trace(self.matrices[index])

    def positive_semidefinite(self, index):
        """Check whether the matrix is positive semidefinite by Sylvester's_criterion"""
        return np.all(np.linalg.eigvals(self.matrices[index]) > 0)

    def check_valid(self):
        """Check whether the matrix has trace 1 and is positive semidefinite"""
        for i in range(0, self.matrices.shape[0]):
            if self.trace(i) != 1 or not self.positive_semidefinite(i):
                return False
        return True

    def spectral(self, index):
        """Return the spectral of the DensityMatrix"""
        return list(np.linalg.eigvals(self.matrices[index]))

    def tensor(self, other):
        """Return self tensor other(Notice the order)
        Args:
            other (DensityMatrix: Another density matrix
        """
        self.matrices = DensityMatrix.kron_b(self.matrices, other.matrices, self.n_wires)

    def expand(self, other):
        """Return other tensor self(Notice the order)
        Args:
            other (DensityMatrix: Another density matrix
        """
        temp = DensityMatrix.kron_b(other.matrices, self.matrices, other.n_wires, self.n_wires)
        self.matrices = temp.reshape([self.matrices.shape[0]] + [2] * (2 * (self.n_wires + other.n_wires)))
        self.n_wires = self.n_wires + other.n_wires

    def clone_matrix(self, existing_matrix: torch.Tensor):
        self.matrices = existing_matrix.matrices.clone()

    def set_matrix(self, matrix: Union[torch.tensor, List]):
        matrix = torch.tensor(matrix, dtype=C_DTYPE).to(self.matrix.device)
        repeat_times = [self._bsz] + [1] * len(self.matrix.shape)
        self.matrices = self.matrix.repeat(*repeat_times).to(self.matrix.device)

    def reset_matrix(self, bsz):
        repeat_times = [bsz] + [1] * len(self.matrix.shape)
        self.matrices = self.matrix.repeat(*repeat_times).to(self.matrix.device)

    def get_matrix(self, bindex: int):
        return torch.reshape(self.matrices[bindex], [2 ** self.n_wires, 2 ** self.n_wires])

    def get_tensor(self, bindex: int):
        return self.matrices[bindex]

    def get_matrices(self):
        return self.matrices

    def evolve(self, operator):
        """Evolve the density matrix in batchmode         
           operator has size [2**(2*self.n_wires),2**(2*self.n_wires)]           
        """
        """Convert the matrix to vector of shape [bsz,2**(2*self.n_wires)]  
           Return U rho U^\dagger                
        """
        bsz = self.matrix.shape[0]
        expand_shape = [bsz] + list(operator.shape)

        new_matrix = operator.expand(expand_shape).bmm(torch.reshape(self.matrix, [bsz, 2 ** (2 * self.n_wires)]))
        self.matrices = torch.reshape(new_matrix, [bsz, 2 ** self.n_wires, 2 ** self.n_wires])

    def expectation(self):
        """Expectation of a measurement              
        """
        return

    # def expval(self, mat_name, wires):
    #
    #     if isinstance(wires, int):
    #         wires = [wires]
    #     density = self.matrices
    #     mat = mat_dict[mat_name]
    #     device_wires = wires
    #     n_qubit = int((density.dim() - 1) / 2)
    #     mat = mat.type(C_DTYPE).to(density.device)
    #
    #     """
    #     Compute rho*U^\dagger
    #     """
    #     devices_dims = [w + 1 + n_qubit for w in device_wires]
    #     permute_to = list(range(density.dim()))
    #     for d in sorted(devices_dims, reverse=True):
    #         del permute_to[d]
    #     permute_to = permute_to + devices_dims
    #     permute_back = list(np.argsort(permute_to))
    #     original_shape = density.shape
    #     permuted = density.permute(permute_to).reshape(
    #             [original_shape[0], -1, mat.shape[-1]])
    #     if len(mat.shape) > 2:
    #         # both matrix and state are in batch mode
    #         # matdag is the dagger of mat
    #         # matdag = torch.conj(mat.permute([0, 2, 1]))
    #         new_density = permuted.bmm(mat)
    #     else:
    #         # matrix no batch, state in batch mode
    #         # matdag = torch.conj(mat.permute([1, 0]))
    #         bsz = permuted.shape[0]
    #         expand_shape = [bsz] + list(mat.shape)
    #         new_density = permuted.bmm(mat.expand(expand_shape))
    #     new_density = new_density.view(original_shape).permute(permute_back)
    #     # new_density_trace = torch.vmap(torch.trace)(new_density) this requires experimental version, maybe not a good idea
    #     new_density_trace = torch.einsum('bii->b', new_density.reshape(density.shape[0], 2 ** self.n_wires, 2 ** self.n_wires))
    #     return new_density_trace

    def set_from_state(self, probs, states: Union[torch.Tensor, List]):
        """Get the density matrix of a mixed state.
           Args:
             probs:List of probability of each state
             states:List of state.
           For example:
             probs:[0.5,0.5],states:[|00>,|11>]
           Then the corresponding matrix is: 0.5|00><00|+0.5|11><11|
            0.5, 0, 0, 0
            0  , 0, 0, 0
            0  , 0, 0, 0
            0 ,  0, 0, 0.5 
            self._matrix[00][00]=self._matrix[11][11]=0.5
        """
        for i in range(0, len(probs)):
            self.state_list
        _matrix = torch.zeros(2 ** (2 * self.n_wires), dtype=C_DTYPE)
        _matrix = torch.reshape(_matrix, [2 ** self.n_wires, 2 ** self.n_wires])
        for i in range(0, len(probs)):
            row = torch.reshape(states[i], [2 ** self.n_wires, 1])
            col = torch.reshape(states[i], [1, 2 ** self.n_wires])
            _matrix = _matrix + probs[i] * torch.matmul(row, col)
        self.matrix = torch.reshape(_matrix, [2] * (2 * self.n_wires))
        return

    def _add(self, other):
        """Return self + other
        Args:
            other (complex): a complex number.
        """
        if not isinstance(other, DensityMatrix):
            other = DensityMatrix(other)
        if not self.matrix.shape == other.matrix.shape:
            raise ("Two density matrix must have the same shape.")
        ret = copy.copy(self)
        ret.matrix = self.matrix + other.matrix
        return ret

    def _multiply(self, other):
        """Return other * self.
        Args:
            other (complex): a complex number.
        """
        ret = copy.copy(self)
        ret.matrix = other * self.matrix
        return ret

    def purity(self):
        """Calculate the purity of the DensityMatrix defined as \gamma=tr(\rho^2)
        """
        return torch.trace(torch.matmul(self.matrix, self.matrix))

    def partial_trace_tq(self, dims: List[int]):
        """Calculate the partial trace of given sub-dimension, return a new density_matrix
        Args:
            dims:The list of sub-dimension
            For example, If we have 3 qubit, the matrix shape is (8,8),
            We want to do partial trace to qubit 0,2, dims=[0,2].
            First, the matrix should be reshped to (2,2,2,2,2,2)
            then we call  np.einsum('ijiiqi->jq', reshaped_dm)
        """
        dimlist = sorted(dims, reverse=True)
        traced = torch.reshape(self.matrices, [self._bsz] + [2] * (2 * self.n_wires)).clone()
        traced = np.array(traced)
        index = 0
        for dim in dimlist:
            traced = np.trace(traced, dim + 1, dim + self.n_wires - index)
            index += 1
        self.n_wires = self.n_wires - index
        self.matrices = torch.tensor(traced)
        return self.matrices

    def partial_trace(self, dims: List[int]):
        """Calculate the partial trace of given sub-dimension, return a new density_matrix
        Args:
            dims:The list of sub-dimension
            For example, If we have 3 qubit, the matrix shape is (8,8),
            We want to do partial trace to qubit 0,2, dims=[0,2].
            First, the matrix should be reshped to (2,2,2,2,2,2)
            then we call  np.einsum('ijiiqi->jq', reshaped_dm)
        """

        # This is taken from the Google book
        for idx, val in enumerate(dims):
            # nbits = int((self.matrix.dim() - 1) / 2)
            # nbits = int(math.log2(self.matrix.shape[0]))
            if val > self.n_wires:
                raise AssertionError('Error partial_trace, invalid index (>self.n_wires).')
            self.matrices = self._partial_trace(val).reshape([self.matrices.shape[0]] + [2] * (2 * (self.n_wires - 1)))
            self.n_wires -= 1


            # Tracing out a bit means that rho is now 1 bit smaller, the
            # indices right to the traced out qubit need to shift left by 1.
            # Example, to trace out bits 2, 4:
            # Before:
            #    qubit 0  1  2  3  4  5
            #          a  b  c  d  e  f
            # Trace out 2:
            #    qubit 0  1 <-  3  4  5
            #    qubit 0  1  2  3  4
            #          a  b  d  e  f
            # Trace out 4 (is now 3)
            #    qubit 0  1  2  <-  4
            #    qubit 0  1  2  3
            #          a  b  d  f
            for i in range(idx + 1, len(dims)):
                dims[i] = dims[i] - 1

    @staticmethod
    def kron_b(a: torch.Tensor, b: torch.Tensor, n_wires_a, n_wires_b):
        """
        from here: https://github.com/bayer-science-for-a-better-life/phc-gnn/blob/e802868bea7b9d1cad15c8227b109a8b4ca2a8e7/phc/hypercomplex/kronecker.py#L35-L48
        Batched Version of Kronecker Products
        :param a: has shape (b, a, c)
        :param b: has shape (b, k, p)
        :return: (b, ak, cp)
        """
        # assert a.dim() == 3 and b.dim() == 3
        assert a.dim() == b.dim()
        if a.dim() > 3:
            a = a.reshape(a.shape[0], 2 ** n_wires_a, 2 ** n_wires_b)
            b = b.reshape(b.shape[0], 2 ** n_wires_a, 2 ** n_wires_b)

        res = torch.einsum('bac,bkp->bakcp', a, b).view(a.size(0),
                                                        a.size(1) * b.size(1),
                                                        a.size(2) * b.size(2))
        return res

    def _partial_trace(self, dim):
        bsz = self.matrices.shape[0]
        _matrices = self.matrices.reshape([bsz, 2 ** self.n_wires, 2 ** self.n_wires])
        repeat_shape = [bsz] + [1, 1]
        eye = torch.eye(2, dtype=C_DTYPE).repeat(*repeat_shape)
        zero = torch.tensor([1.0, 0.0], dtype=C_DTYPE).repeat(*repeat_shape)
        one = torch.tensor([0.0, 1.0], dtype=C_DTYPE).repeat(*repeat_shape)

        p0 = p1 = torch.tensor(1.0).repeat(*repeat_shape)
        # this for loop could be optimised
        for idx in range(self.n_wires):
            if idx == dim:
                p0 = DensityMatrix.kron_b(p0, zero, self.n_wires, self.n_wires)
                p1 = DensityMatrix.kron_b(p1, one, self.n_wires, self.n_wires)
            else:
                p0 = DensityMatrix.kron_b(p0, eye, self.n_wires, self.n_wires)
                p1 = DensityMatrix.kron_b(p1, eye, self.n_wires, self.n_wires)
        rho = _matrices
        rho0 = torch.bmm(p0.to(self.matrix.device), rho.to(self.matrix.device))
        rho0 = torch.bmm(rho0.to(self.matrix.device), torch.transpose(p0, 1, 2).to(self.matrix.device))
        rho1 = torch.bmm(p1.to(self.matrix.device), rho.to(self.matrix.device))
        rho1 = torch.bmm(rho1.to(self.matrix.device), torch.transpose(p1, 1, 2).to(self.matrix.device))
        return rho0 + rho1

    @property
    def name(self):
        return self.__class__.__name__

    def __repr__(self):
        return f"Density Matrix"

    def expval(self, mat_name, wires):
        return dfunc.expval(self,
                     mat_name=mat_name,
                     wires=wires,
                     n_wires=self.n_wires)

    def hadamard(self,
                 wires: Union[List[int], int],
                 inverse: bool = False,
                 comp_method: str = 'bmm'):
        dfunc.hadamard(self,
                       wires=wires,
                       inverse=inverse,
                       comp_method=comp_method)

    def shadamard(self,
                  wires: Union[List[int], int],
                  inverse: bool = False,
                  comp_method: str = 'bmm'):
        dfunc.shadamard(self,
                        wires=wires,
                        inverse=inverse,
                        comp_method=comp_method)

    def paulix(self,
               wires: Union[List[int], int],
               inverse: bool = False,
               comp_method: str = 'bmm'):
        dfunc.paulix(self,
                     wires=wires,
                     inverse=inverse,
                     comp_method=comp_method)

    def pauliy(self,
               wires: Union[List[int], int],
               inverse: bool = False,
               comp_method: str = 'bmm'):
        dfunc.pauliy(self,
                     wires=wires,
                     inverse=inverse,
                     comp_method=comp_method)

    def pauliz(self,
               wires: Union[List[int], int],
               inverse: bool = False,
               comp_method: str = 'bmm'):
        dfunc.pauliz(self,
                     wires=wires,
                     inverse=inverse,
                     comp_method=comp_method)

    def i(self,
          wires: Union[List[int], int],
          inverse: bool = False,
          comp_method: str = 'bmm'):
        dfunc.i(self,
                wires=wires,
                inverse=inverse,
                comp_method=comp_method)

    def s(self,
          wires: Union[List[int], int],
          inverse: bool = False,
          comp_method: str = 'bmm'):
        dfunc.s(self,
                wires=wires,
                inverse=inverse,
                comp_method=comp_method)

    def t(self,
          wires: Union[List[int], int],
          inverse: bool = False,
          comp_method: str = 'bmm'):
        dfunc.t(self,
                wires=wires,
                inverse=inverse,
                comp_method=comp_method)

    def sx(self,
           wires: Union[List[int], int],
           inverse: bool = False,
           comp_method: str = 'bmm'):
        dfunc.sx(self,
                 wires=wires,
                 inverse=inverse,
                 comp_method=comp_method)

    def cnot(self,
             wires: Union[List[int], int],
             inverse: bool = False,
             comp_method: str = 'bmm'):
        dfunc.cnot(self,
                   wires=wires,
                   inverse=inverse,
                   comp_method=comp_method)

    def cz(self,
           wires: Union[List[int], int],
           inverse: bool = False,
           comp_method: str = 'bmm'):
        dfunc.cz(self,
                 wires=wires,
                 inverse=inverse,
                 comp_method=comp_method)

    def cy(self,
           wires: Union[List[int], int],
           inverse: bool = False,
           comp_method: str = 'bmm'):
        dfunc.cy(self,
                 wires=wires,
                 inverse=inverse,
                 comp_method=comp_method)

    def swap(self,
             wires: Union[List[int], int],
             inverse: bool = False,
             comp_method: str = 'bmm'):
        dfunc.swap(self,
                   wires=wires,
                   inverse=inverse,
                   comp_method=comp_method)

    def sswap(self,
              wires: Union[List[int], int],
              inverse: bool = False,
              comp_method: str = 'bmm'):
        dfunc.sswap(self,
                    wires=wires,
                    inverse=inverse,
                    comp_method=comp_method)

    def cswap(self,
              wires: Union[List[int], int],
              inverse: bool = False,
              comp_method: str = 'bmm'):
        dfunc.cswap(self,
                    wires=wires,
                    inverse=inverse,
                    comp_method=comp_method)

    def toffoli(self,
                wires: Union[List[int], int],
                inverse: bool = False,
                comp_method: str = 'bmm'):
        dfunc.toffoli(self,
                      wires=wires,
                      inverse=inverse,
                      comp_method=comp_method)

    def multicnot(self,
                  wires: Union[List[int], int],
                  inverse: bool = False,
                  comp_method: str = 'bmm'):

        dfunc.multicnot(self,
                        wires=wires,
                        inverse=inverse,
                        comp_method=comp_method)

    def multixcnot(self,
                   wires: Union[List[int], int],
                   inverse: bool = False,
                   comp_method: str = 'bmm'):

        dfunc.multixcnot(self,
                         wires=wires,
                         inverse=inverse,
                         comp_method=comp_method)

    def rx(self,
           wires: Union[List[int], int],
           params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
           inverse: bool = False,
           comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        dfunc.rx(self,
                 wires=wires,
                 params=params,
                 inverse=inverse,
                 comp_method=comp_method)

    def ry(self,
           wires: Union[List[int], int],
           params: torch.Tensor,
           inverse: bool = False,
           comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        dfunc.ry(self,
                 wires=wires,
                 params=params,
                 inverse=inverse,
                 comp_method=comp_method)

    def rz(self,
           wires: Union[List[int], int],
           params: torch.Tensor,
           inverse: bool = False,
           comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        dfunc.rz(self,
                 wires=wires,
                 params=params,
                 inverse=inverse,
                 comp_method=comp_method)

    def rxx(self,
            wires: Union[List[int], int],
            params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
            inverse: bool = False,
            comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        dfunc.rxx(self,
                  wires=wires,
                  params=params,
                  inverse=inverse,
                  comp_method=comp_method)

    def ryy(self,
            wires: Union[List[int], int],
            params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
            inverse: bool = False,
            comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        dfunc.ryy(self,
                  wires=wires,
                  params=params,
                  inverse=inverse,
                  comp_method=comp_method)

    def rzz(self,
            wires: Union[List[int], int],
            params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
            inverse: bool = False,
            comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        dfunc.rzz(self,
                  wires=wires,
                  params=params,
                  inverse=inverse,
                  comp_method=comp_method)

    def rzx(self,
            wires: Union[List[int], int],
            params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
            inverse: bool = False,
            comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        dfunc.rzx(self,
                  wires=wires,
                  params=params,
                  inverse=inverse,
                  comp_method=comp_method)

    def phaseshift(self,
                   wires: Union[List[int], int],
                   params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
                   inverse: bool = False,
                   comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        dfunc.phaseshift(self,
                         wires=wires,
                         params=params,
                         inverse=inverse,
                         comp_method=comp_method)

    def rot(self,
            wires: Union[List[int], int],
            params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
            inverse: bool = False,
            comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        if params.dim() == 1:
            params = params.unsqueeze(0)

        dfunc.rot(self,
                  wires=wires,
                  params=params,
                  inverse=inverse,
                  comp_method=comp_method)

    def multirz(self,
                wires: Union[List[int], int],
                params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
                inverse: bool = False,
                comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        dfunc.multirz(self,
                      wires=wires,
                      params=params,
                      inverse=inverse,
                      comp_method=comp_method)

    def crx(self,
            wires: Union[List[int], int],
            params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
            inverse: bool = False,
            comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        dfunc.crx(self,
                  wires=wires,
                  params=params,
                  inverse=inverse,
                  comp_method=comp_method)

    def cry(self,
            wires: Union[List[int], int],
            params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
            inverse: bool = False,
            comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        dfunc.cry(self,
                  wires=wires,
                  params=params,
                  inverse=inverse,
                  comp_method=comp_method)

    def crz(self,
            wires: Union[List[int], int],
            params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
            inverse: bool = False,
            comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        dfunc.crz(self,
                  wires=wires,
                  params=params,
                  inverse=inverse,
                  comp_method=comp_method)

    def crot(self,
             wires: Union[List[int], int],
             params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
             inverse: bool = False,
             comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        if params.dim() == 1:
            params = params.unsqueeze(0)

        dfunc.crot(self,
                   wires=wires,
                   params=params,
                   inverse=inverse,
                   comp_method=comp_method)

    def u1(self,
           wires: Union[List[int], int],
           params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
           inverse: bool = False,
           comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        dfunc.u1(self,
                 wires=wires,
                 params=params,
                 inverse=inverse,
                 comp_method=comp_method)

    def u2(self,
           wires: Union[List[int], int],
           params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
           inverse: bool = False,
           comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        if params.dim() == 1:
            params = params.unsqueeze(0)

        dfunc.u2(self,
                 wires=wires,
                 params=params,
                 inverse=inverse,
                 comp_method=comp_method)

    def u3(self,
           wires: Union[List[int], int],
           params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
           inverse: bool = False,
           comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        if params.dim() == 1:
            params = params.unsqueeze(0)

        dfunc.u3(self,
                 wires=wires,
                 params=params,
                 inverse=inverse,
                 comp_method=comp_method)

    def cu1(self,
            wires: Union[List[int], int],
            params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
            inverse: bool = False,
            comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        if params.dim() == 1:
            params = params.unsqueeze(0)

        dfunc.cu1(self,
                  wires=wires,
                  params=params,
                  inverse=inverse,
                  comp_method=comp_method)

    def cu2(self,
            wires: Union[List[int], int],
            params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
            inverse: bool = False,
            comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        if params.dim() == 1:
            params = params.unsqueeze(0)

        dfunc.cu2(self,
                  wires=wires,
                  params=params,
                  inverse=inverse,
                  comp_method=comp_method)

    def cu3(self,
            wires: Union[List[int], int],
            params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
            inverse: bool = False,
            comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        if params.dim() == 1:
            params = params.unsqueeze(0)

        dfunc.cu3(self,
                  wires=wires,
                  params=params,
                  inverse=inverse,
                  comp_method=comp_method)

    def qubitunitary(self,
                     wires: Union[List[int], int],
                     params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
                     inverse: bool = False,
                     comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.tensor(params, dtype=C_DTYPE)
        else:
            params = torch.tensor([params], dtype=C_DTYPE)

        dfunc.qubitunitary(self,
                           wires=wires,
                           params=params,
                           inverse=inverse,
                           comp_method=comp_method)

    def qubitunitaryfast(self,
                         wires: Union[List[int], int],
                         params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
                         inverse: bool = False,
                         comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.tensor(params, dtype=C_DTYPE)
        else:
            params = torch.tensor([params], dtype=C_DTYPE)

        dfunc.qubitunitaryfast(self,
                               wires=wires,
                               params=params,
                               inverse=inverse,
                               comp_method=comp_method)

    def qubitunitarystrict(self,
                           wires: Union[List[int], int],
                           params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
                           inverse: bool = False,
                           comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.tensor(params, dtype=C_DTYPE)
        else:
            params = torch.tensor([params], dtype=C_DTYPE)

        dfunc.qubitunitarystrict(self,
                                 wires=wires,
                                 params=params,
                                 inverse=inverse,
                                 comp_method=comp_method)

    def single_excitation(self,
                          wires: Union[List[int], int],
                          params: Union[torch.Tensor, np.ndarray, List[float], List[int], int, float],
                          inverse: bool = False,
                          comp_method: str = 'bmm'):

        if isinstance(params, Iterable):
            params = torch.Tensor(params)
        else:
            params = torch.Tensor([params])

        dfunc.single_excitation(self,
                                wires=wires,
                                params=params,
                                inverse=inverse,
                                comp_method=comp_method)

    h = hadamard
    sh = shadamard
    x = paulix
    y = pauliy
    z = pauliz
    xx = rxx
    yy = ryy
    zz = rzz
    zx = rzx
    cx = cnot
    ccnot = toffoli
    ccx = toffoli
    u = u3
    cu = cu3
    p = phaseshift
    cp = cu1
    cr = cu1
    cphase = cu
