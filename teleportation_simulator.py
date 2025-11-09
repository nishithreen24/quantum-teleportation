from operator_toolkit import *
import numpy as np
import matplotlib.pyplot as plt

class DensityMatrix:
    def __init__(self, data):
        if isinstance(data, Operators):
            self.rho = data
        elif isinstance(data, Kets):
            self.rho = Operators(np.outer(data.ket, data.ket))
        else:
            print("Incorrect data")
    def purity(self):
        rho_squared = self.rho @ self.rho
        return rho_squared.trace()
    def entropy(self):
        eigenvalues = np.linalg.eigvalsh(self.rho.operator)
        eigenvalues = eigenvalues[eigenvalues > 1e-10]
        return -np.sum(eigenvalues * np.log2(eigenvalues))
            
ket0 = Kets([1, 0])
ket1 = Kets([0, 1])

phiplus = (1/np.sqrt(2))*(ket0*ket0 + ket1*ket1)
phiminus = (1/np.sqrt(2))*(ket0*ket0 - ket1*ket1)
psiplus = (1/np.sqrt(2))*(ket0*ket1 + ket1*ket0)
psiminus = (1/np.sqrt(2))*(ket0*ket1 - ket1*ket0)
#print(5)
#rho = Operators(np.outer(phiplus.ket, phiplus.ket))
rho = DensityMatrix(phiplus)
print(rho.rho.operator)
print(phiplus.ket)
print(rho.purity())
print(rho.entropy())

I, sigz, sigx, sigy = Operators.pauli_matrices()

class QuantumChannel:
    def __init__(self, kraus_ops):
        self.kraus_ops = [Operators(E) for E in kraus_ops]
        assert self.is_cptp(), "Kraus operators must satisfy completeness"
    def is_cptp(self):
        return np.allclose(np.eye(self.kraus_ops[0].operator.shape[0]), sum((E.dagger() @ E).operator for E in self.kraus_ops))
    def apply(self, rho):
        if (isinstance(rho, DensityMatrix)):
            rho = rho.rho
        out = Operators(sum((E.dagger() @ rho @ E).operator for E in self.kraus_ops))
        rhobar = DensityMatrix([1, 0])
        rhobar.rho = out
        return rhobar
    def compose(self, other):
        composition = QuantumChannel([1, 0])
        if (isinstance(other, QuantumChannel)):
            composition.kraus_ops = [Operators(self.kraus_ops[i] @ other.karus_ops[i]) for i in range(self.kraus_ops)]
            return composition

    @staticmethod
    def phase_flip(p):
        E0 = np.sqrt(1-p)*I.operator
        E1 = np.sqrt(p)* sigz.operator
        return QuantumChannel([E0, E1])

    @staticmethod
    def bit_flip(p):
        E0 = np.sqrt(1-p)*I.operator
        E1 = np.sqrt(p)* sigx.operator
        return QuantumChannel([E0, E1])
    
    @staticmethod
    def depolarizing(p):
        E0 = np.sqrt(1-p) * I.operator
        E1 = np.sqrt(p/3) * sigx.operator
        E2 = np.sqrt(p/3) * sigy.operator 
        E3 = np.sqrt(p/3) * sigz.operator   
        return QuantumChannel([E0, E1, E2, E3])
    
    @staticmethod
    def amplitude_damping(gamma):
        E0 = np.array([[1, 0], [0, np.sqrt(1-gamma)]])
        E1 = np.array([[0, np.sqrt(gamma)], [0, 0]])
        return QuantumChannel([E0, E1])
    
    @staticmethod
    def phase_damping(gamma):
        el0 = DensityMatrix(ket0)
        el1 = DensityMatrix(ket1)

        E0 = el0.rho.operator + np.sqrt(1-gamma) * el1.rho.operator
        E1 = np.sqrt(gamma)*el1.rho.operator
        return QuantumChannel([E0, E1])
    @staticmethod
    def teleport():
        a = np.sqrt(1/2)
        b = np.sqrt(1/2)
        psi = a*ket0 + b*ket1
        initial_state = psi*phiplus
        rho_initial = DensityMatrix(initial_state)

        P0 = Operators(np.outer(phiplus.ket, phiplus.ket)) * I
        P1 = Operators(np.outer(phiminus.ket, phiminus.ket)) * I
        P2 = Operators(np.outer(psiplus.ket, psiplus.ket)) * I
        P3 = Operators(np.outer(psiminus.ket, psiminus.ket)) * I

        P = [P0, P1, P2, P3]

        def povm(state, projections):
            results = []
            for Pi in P:
                #print(Pi.operator.shape)
                #print(rho_initial.rho.operator.shape)
                post = Pi @ rho_initial.rho @ Pi.dagger()
                pi = np.real(post.trace())
                if pi > 1e-10:
                    rhoi = post*(1/pi)
                else:
                    rhoi = Operators(np.zeros_like(post.operator))
                results.append((pi, rhoi))
            return results
        
        results = povm(rho_initial, P)
        bob_states = []
        for pi, rhoi in results:
            rho_bob = rhoi.partial_trace(dims = (4, 2), trace_out = 0)
            bob_states.append((pi, rho_bob))

        corrections = [I, sigz, sigx, (sigx @ sigz)]
        correct_states = []
        for (pi, rho_bob), U in zip(bob_states, corrections):
            correct_states.append((pi, U @ rho_bob @ U.dagger()))

        fidelity = 0
        for pi, correct_state in correct_states:
            #print(psi.ket.shape)
            #print(correct_state.operator.shape)
            #print(Bras(psi.ket).bra.shape)
            fidelity += pi * (Bras(psi.ket) @ (correct_state @ psi))

        return fidelity
            
    @staticmethod
    def noisy_teleport(p_a, p_b, a, b):
        Q_a = QuantumChannel.depolarizing(p_a)
        Q_b = QuantumChannel.depolarizing(p_b)

        rho_phiplus = phiplus @ Bras(phiplus.ket)
        rho_noisy = Operators(np.zeros((4, 4), dtype=complex))

        print(rho_phiplus.operator.shape)
        print((Q_a.kraus_ops[0] * Q_b.kraus_ops[0]).operator.shape)
        print(rho_noisy.operator.shape)
        for i in range(len(Q_a.kraus_ops)):
            rho_noisy += (Q_a.kraus_ops[i] * Q_b.kraus_ops[i]) @ rho_phiplus @ (Q_a.kraus_ops[i] * Q_b.kraus_ops[i]).dagger()
        #return(rho_noisy.operator.shape)
        #a = np.sqrt(1/2)
        #b = np.sqrt(1/2)
        psi = a*ket0 + b*ket1
        rho = psi @ Bras(psi.ket)
        rho_in = rho * rho_noisy
        rho_initial = DensityMatrix(rho_in)
        P0 = Operators(np.outer(phiplus.ket, phiplus.ket)) * I
        P1 = Operators(np.outer(phiminus.ket, phiminus.ket)) * I
        P2 = Operators(np.outer(psiplus.ket, psiplus.ket)) * I
        P3 = Operators(np.outer(psiminus.ket, psiminus.ket)) * I

        P = [P0, P1, P2, P3]

        def povm(state, projections):
            results = []
            for Pi in P:
                #print(Pi.operator.shape)
                #print(rho_initial.rho.operator.shape)
                post = Pi @ rho_initial.rho @ Pi.dagger()
                pi = np.real(post.trace())
                if pi > 1e-10:
                    rhoi = post*(1/pi)
                else:
                    rhoi = Operators(np.zeros_like(post.operator))
                results.append((pi, rhoi))
            return results
        

        results = povm(rho_initial, P)
        print(type(results[0][1].operator[0][0]))
        bob_states = []
        for pi, rhoi in results:
            rho_bob = rhoi.partial_trace(dims = (4, 2), trace_out = 0)
            bob_states.append((pi, rho_bob))


        corrections = [I, sigz, sigx, (sigx @ sigz)]
        correct_states = []
        for (pi, rho_bob), U in zip(bob_states, corrections):
            correct_states.append((pi, U @ rho_bob @ U.dagger()))

        fidelity = 0
        for pi, correct_state in correct_states:
            #print(psi.ket.shape)
            #print(correct_state.operator.shape)
            #print(Bras(psi.ket).bra.shape)
            fidelity += pi * (Bras(psi.ket) @ (correct_state @ psi))

        return fidelity
    

    
print(QuantumChannel.teleport())
print(QuantumChannel.noisy_teleport(0, 0, np.sqrt(1/2), np.sqrt(1/2)))

G = np.arange(0, 1, 0.001)
purity = np.zeros((len(G)))
entropy = np.zeros((len(G)))
critical_gamma = 0
for i in range(len(G)):
    rho = DensityMatrix(np.sqrt(1/2)*(ket0+ket1))
    Q = QuantumChannel.amplitude_damping(gamma=G[i])
    damped_rho = Q.apply(rho=rho)
    
    purity[i] = damped_rho.purity()
    entropy[i] = damped_rho.entropy()
plt.title("Change in Purity for Amplitude Damping for equal Superposition State")
plt.xlabel("gamma")
plt.ylabel("purity")
plt.grid()
plt.plot(G, purity)
plt.show()

plt.title("Change in Entropy for Amplitude Damping for equal Superposition State")
plt.xlabel("gamma")
plt.ylabel("Von Neumann Entropy")
plt.grid()
plt.plot(G, entropy)
plt.show()


P = np.arange(0, 0.5, 0.001)
A = []
B = []
#for i in range(10):
F = np.zeros((len(P)), dtype=complex)
a = np.random.uniform(0.0, 1.0)
A.append(a)
b = np.sqrt(1-a**2)
B.append(b)

critical_p = 0
for j in range(len(P)):
    F[j] = QuantumChannel.noisy_teleport(P[j], P[j], a, b)
    if (F[j]<(2/3)):
        critical_p = P[j]
    #plt.subplot(5, 2, i+1)
plt.plot(P, F)
plt.grid()
plt.xlabel("p")
plt.ylabel("F(p)")
plt.title("Change in Fidelity for |psi> = "+ str(np.round(a, 3)) + "|0> + "+ str(np.round(b, 3)) + "|1>")


plt.show()
print("a = ", a)
print("b = ", b)
print(critical_p)