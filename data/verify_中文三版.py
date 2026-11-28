"""Independent checks for additions prompted by the 2022 third edition.

Numerical checks support the derivations; no student score or MATLAB run is implied.
"""
from pathlib import Path
import json
from math import factorial
import numpy as np
from scipy.optimize import brentq, minimize_scalar

checks = []


def close(name, actual, expected, tolerance=1e-10):
    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    assert error < tolerance, (name, error, tolerance)
    checks.append(dict(name=name, max_abs_error=error, tolerance=tolerance))


# Directly sum an infinite-support example at several points in its ROC.
for z in [.3, -.7, .2+.4j, 2j]:
    series = sum(z**(-n)/factorial(n) for n in range(90))
    close(f'nonrational exponential series z={z}', series, np.exp(1/z), 1e-9)
close('nonrational sequence absolute sum', sum(1/factorial(n) for n in range(90)), np.e)

# Direct finite DTFT of a complex even sequence, without symmetry shortcuts.
w = np.linspace(-np.pi, np.pi, 501)
dtft = np.exp(-1j*np.outer(w, [-1, 1])) @ np.array([1j, 1j])
close('complex even DTFT', dtft, 2j*np.cos(w))
close('even is not necessarily real', dtft[250], 2j)

# Locate the actual finite rectangular-window sidelobe, not its midpoint.
window_results = []
for length in [9, 51, 1001]:
    def magnitude(v):
        return abs(np.sin(length*v/2)/np.sin(v/2))/length
    optimum = minimize_scalar(lambda v: -magnitude(v), bounds=(2*np.pi/length, 4*np.pi/length), method='bounded', options={'xatol': 1e-15})
    midpoint = 3*np.pi/length
    assert magnitude(optimum.x) > magnitude(midpoint)
    checks.append(dict(name=f'rectangular peak differs from midpoint L={length}', passed=True))
    window_results.append(dict(length=length, peak_frequency=float(optimum.x), peak_ratio=float(magnitude(optimum.x)), midpoint_ratio=float(magnitude(midpoint))))
v = brentq(lambda t: np.sin(t)-t*np.cos(t), np.pi+.01, 1.5*np.pi-.01)
close('limiting rectangular first sidelobe', abs(np.sin(v)/v), .21723362821122166)
for order in [2, 4, 8, 26, 50]:
    samples = np.hanning(order+1)
    close(f'symmetric Hann DC M={order}', samples.sum(), order/2)

# Sum all four spectral aliases independently at interior frequencies.
def spectrum(v):
    folded = (v+np.pi) % (2*np.pi) - np.pi
    return (np.abs(folded) < np.pi/3).astype(float)
frequencies = np.array([0., .5*np.pi, .9*np.pi, -.9*np.pi])
alias_sum = sum(spectrum((frequencies-2*np.pi*k)/4) for k in range(4))/4
close('fourfold decimation peak counterexample', alias_sum, [.25, .25, .5, .5])
close('Hann 401 samples span', (401-1)/10000, .04)
close('Hann 400 samples fullwidth estimate Hz', 4*10000/(400-1), 100.25062656641605)

# The negative endpoint squared cannot fit after fractional left shift.
close('Q1.15 positive endpoint', (2**15-1)*2**-15, 1-2**-15)
product = (-8)*(-8)
close('Q1.3 widened product', product*2**-6, 1)
shifted = product*2
wrapped = (shifted+128) % 256 - 128
close('fractional product endpoint overflow', [shifted, wrapped], [128, -128])

# Printed third-edition table G-1 fails the low-frequency bandstop test.
q, k, alpha = 1., 2., 0.
printed_q = -(q*q-2*alpha/(k+1)*q+(k-1)/(k+1))/((k-1)/(k+1)*q*q-2*alpha/(k+1)*q+1)
close('printed bandstop table rejects DC', [printed_q, (1+printed_q)/2], [-1, 0])

result = dict(status='PASS', checks=len(checks), details=checks, rectangular_windows=window_results,
              matlab='Not executed; R2016b behavior checked against MathWorks plus documentation.')
Path(__file__).with_name('中文三版_核验结果.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
print('PASS', len(checks))
