import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import chirp
from scipy.interpolate import interp1d
from scipy.linalg import lstsq
from scipy.optimize import least_squares

def shift_signal(sig, delay, sr, how='cubic'):
    n = np.arange(len(sig))
    time_axis = n / sr
    f = interp1d(time_axis, sig, kind=how, bounds_error=False, fill_value=0.0)
    new_times = time_axis - delay
    return f(new_times)

def get_gcc_phat(s1, s2, sr, limit=None, factor=8):
    total = s1.shape[0] + s2.shape[0]
    S1 = np.fft.rfft(s1, n=total)
    S2 = np.fft.rfft(s2, n=total)
    X = S1 * np.conj(S2)
    den = np.abs(X)
    den[den == 0] = 1e-12
    X /= den
    corr = np.fft.irfft(X, n=total * factor)
    half = int((total * factor - 1) / 2)
    if limit is not None:
        half = min(half, int(np.ceil(limit * sr * factor)))
    corr = np.concatenate((corr[-half:], corr[:half+1]))
    lags = np.arange(-half, half+1) / float(factor)
    peak = np.argmax(np.abs(corr))
    dt = lags[peak] / sr
    return float(dt), corr, lags / sr

def fit_parabola(arr, peak_loc):
    if peak_loc <= 0 or peak_loc >= (len(arr) - 1):
        return peak_loc
    a, b, c = arr[peak_loc-1], arr[peak_loc], arr[peak_loc+1]
    bottom = (a - 2*b + c)
    if bottom == 0:
        return peak_loc
    offset = 0.5 * (a - c) / bottom
    return peak_loc + offset

def solve_position(mic_pos, dt_list, speed=343.0):
    dr = speed * np.asarray(dt_list)
    x_ref, y_ref = mic_pos[0]
    mat = []
    rhs = []
    for j in range(1, len(mic_pos)):
        xj, yj = mic_pos[j]
        drj = dr[j-1]
        mat.append([2*(xj - x_ref), 2*(yj - y_ref)])
        rhs.append((xj*xj + yj*yj) - (x_ref*x_ref + y_ref*y_ref) - drj*drj)
    mat = np.array(mat)
    rhs = np.array(rhs)
    answer, *_ = lstsq(mat, rhs)
    return answer.flatten()

def improve_position(mic_pos, dt_list, speed=343.0, start=None):
    if start is None:
        start = solve_position(mic_pos, dt_list, c=speed)
    def mismatch(point):
        px, py = point
        dist = np.sqrt((mic_pos[:,0]-px)**2 + (mic_pos[:,1]-py)**2)
        pred = dist - dist[0]
        actual = speed * np.asarray(dt_list)
        return pred[1:] - actual
    result = least_squares(mismatch, start, method='lm')
    return result.x

def do_experiment(show_plots=True, use_curve_fit=True, do_refine=True):
    sr = 16000
    sound_speed = 343.0
    length = 0.5
    time_vec = np.arange(0, length, 1/sr)

    spacing = 0.2
    mic_positions = np.array([
        [-spacing/2, -spacing/2],
        [ spacing/2, -spacing/2],
        [ spacing/2,  spacing/2],
        [-spacing/2,  spacing/2],
    ])

    actual_source = np.array([1.2, 0.3])

    pulse_len = int(0.02 * sr)
    pulse_time = np.arange(pulse_len)/sr
    pulse = chirp(pulse_time, f0=100, f1=4000, t1=pulse_time[-1], method='linear') * np.hanning(pulse_len)

    ranges = np.linalg.norm(mic_positions - actual_source, axis=1)
    toa = ranges / sound_speed

    total_points = len(time_vec)
    recorded = np.zeros((len(mic_positions), total_points))

    begin_at = 0.05
    begin_idx = int(begin_at * sr)

    for m in range(len(mic_positions)):
        shifted = shift_signal(pulse, toa[m], sr, how='cubic')
        put_start = begin_idx
        put_end = put_start + len(shifted)
        if put_end > total_points:
            shifted = shifted[:total_points - put_start]
            put_end = total_points
        recorded[m, put_start:put_end] += shifted

    noise_level = 10.0
    pulse_energy = np.mean(pulse**2)
    noise_energy = pulse_energy / (10**(noise_level/10))
    noise_signal = np.sqrt(noise_energy) * np.random.randn(*recorded.shape)
    recorded_noisy = recorded + noise_signal

    dt_estimates = []
    cc_data = []
    mic_pairs = []
    search_window = 0.01
    interp_factor = 8
    reference = recorded_noisy[0]
    for m in range(1, len(mic_positions)):
        dt, cc, lags = get_gcc_phat(reference, recorded_noisy[m], sr, limit=search_window, factor=interp_factor)
        if use_curve_fit:
            rough_peak = int(np.argmax(np.abs(cc)))
            fine_peak = fit_parabola(cc, rough_peak)
            middle = (len(cc)-1) // 2
            samples_off = fine_peak - middle
            dt = float(samples_off / interp_factor / sr)
        dt_estimates.append(dt)
        cc_data.append((cc, lags))
        mic_pairs.append((0, m))

    dt_estimates = np.array(dt_estimates)

    rough_pos = solve_position(mic_positions, dt_estimates, speed=sound_speed)

    if do_refine:
        final_pos = improve_position(mic_positions, dt_estimates, speed=sound_speed, start=rough_pos)
    else:
        final_pos = rough_pos

    difference = np.linalg.norm(final_pos - actual_source)

    print("Actual location:", actual_source)
    print("Final estimate:", final_pos)
    print("First guess:", rough_pos)
    print("Distance off:", difference)
    print("Time differences:", dt_estimates)

    if show_plots:
        plt.figure(figsize=(6,6))
        plt.scatter(mic_positions[:,0], mic_positions[:,1], marker='o', s=80, label='mics')
        for k, (mx,my) in enumerate(mic_positions):
            plt.text(mx+0.005, my+0.005, f"M{k}", fontsize=10)
        plt.scatter(actual_source[0], actual_source[1], marker='x', s=100, label='Actual')
        plt.scatter(final_pos[0], final_pos[1], marker='^', s=100, label='Final')
        plt.scatter(rough_pos[0], rough_pos[1], marker='s', s=80, label='First')
        plt.title("Setup")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.axis('equal')
        plt.grid(True)
        plt.legend()
        plt.show()

        view_len = int(0.08 * sr)
        view_start = begin_idx - int(0.01*sr)
        if view_start < 0:
            view_start = 0
        view_end = view_start + view_len
        fig, axes = plt.subplots(len(mic_positions), 1, figsize=(8,6), sharex=True)
        for m in range(len(mic_positions)):
            axes[m].plot(np.arange(view_start, view_end)/sr, recorded_noisy[m, view_start:view_end])
            axes[m].set_ylabel(f"M{m}")
        axes[-1].set_xlabel("time")
        plt.suptitle("Signals (zoomed)")
        plt.show()

        for k, (cc, lags) in enumerate(cc_data):
            plt.figure(figsize=(6,3))
            plt.plot(lags, cc)
            plt.axvline(dt_estimates[k], linestyle='--', color='k', label=f"dt={dt_estimates[k]:.6f}")
            plt.title(f"Mic 0 vs Mic{mic_pairs[k][1]}")
            plt.xlabel("lag")
            plt.ylabel("correlation")
            plt.xlim(-search_window, search_window)
            plt.grid(True)
            plt.legend()
            plt.show()

    return {
        'sr': sr,
        'mic_positions': mic_positions,
        'actual_source': actual_source,
        'final_pos': final_pos,
        'rough_pos': rough_pos,
        'dt_estimates': dt_estimates,
        'recorded_noisy': recorded_noisy
    }

if __name__ == "__main__":
    data = do_experiment(show_plots=True, use_curve_fit=True, do_refine=True)
