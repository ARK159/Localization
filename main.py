import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import chirp
from scipy.interpolate import interp1d
from scipy.linalg import lstsq
from scipy.optimize import least_squares

def fractional_delay(sig, delay_s, fs, kind='cubic'):
    n = np.arange(len(sig))
    t_sig = n / fs
    f = interp1d(t_sig, sig, kind=kind, bounds_error=False, fill_value=0.0)
    shifted_t = t_sig - delay_s
    return f(shifted_t)

def gcc_phat(sig1, sig2, fs, max_tau=None, interp=8):
    n = sig1.shape[0] + sig2.shape[0]
    SIG1 = np.fft.rfft(sig1, n=n)
    SIG2 = np.fft.rfft(sig2, n=n)
    R = SIG1 * np.conj(SIG2)
    denom = np.abs(R)
    denom[denom == 0] = 1e-12
    R /= denom
    cc = np.fft.irfft(R, n=n * interp)
    max_shift = int((n * interp - 1) / 2)
    if max_tau is not None:
        max_shift = min(max_shift, int(np.ceil(max_tau * fs * interp)))
    cc = np.concatenate((cc[-max_shift:], cc[:max_shift+1]))
    shifts = np.arange(-max_shift, max_shift+1) / float(interp)
    tau_idx = np.argmax(np.abs(cc))
    tau = shifts[tau_idx] / fs
    return float(tau), cc, shifts / fs

def parabolic_peak(cc, idx):
    if idx <= 0 or idx >= (len(cc) - 1):
        return idx
    y0, y1, y2 = cc[idx-1], cc[idx], cc[idx+1]
    denom = (y0 - 2*y1 + y2)
    if denom == 0:
        return idx
    shift = 0.5 * (y0 - y2) / denom
    return idx + shift

def tdoa_ls_position(mics, tdoas, c=343.0):
    r = c * np.asarray(tdoas)
    x0, y0 = mics[0]
    A = []
    b = []
    for i in range(1, len(mics)):
        xi, yi = mics[i]
        ri = r[i-1]
        A.append([2*(xi - x0), 2*(yi - y0)])
        b.append((xi**2 + yi**2) - (x0**2 + y0**2) - ri**2)
    A = np.array(A)
    b = np.array(b)
    sol, *_ = lstsq(A, b)
    return sol.flatten()

def tdoa_nonlinear_refine(mics, tdoas, c=343.0, x0=None):
    if x0 is None:
        x0 = tdoa_ls_position(mics, tdoas, c=c)
    def residuals(p):
        px, py = p
        d = np.sqrt((mics[:,0]-px)**2 + (mics[:,1]-py)**2)
        pred_r = d - d[0]
        meas_r = c * np.asarray(tdoas)
        return pred_r[1:] - meas_r
    res = least_squares(residuals, x0, method='lm')
    return res.x

def run_demo(plot=True, use_parabolic_refinement=True, refine_nonlinear=True):
    fs = 16000
    c = 343.0
    duration = 0.5
    t = np.arange(0, duration, 1/fs)

    mic_side = 0.2
    mics = np.array([
        [-mic_side/2, -mic_side/2],
        [ mic_side/2, -mic_side/2],
        [ mic_side/2,  mic_side/2],
        [-mic_side/2,  mic_side/2],
    ])

    src_true = np.array([1.2, 0.3])

    sig_len = int(0.02 * fs)
    sig_t = np.arange(sig_len)/fs
    source_sig = chirp(sig_t, f0=100, f1=4000, t1=sig_t[-1], method='linear') * np.hanning(sig_len)

    distances = np.linalg.norm(mics - src_true, axis=1)
    delays = distances / c

    num_samples = len(t)
    recv = np.zeros((len(mics), num_samples))

    start_time = 0.05
    start_sample = int(start_time * fs)

    for i in range(len(mics)):
        delayed_sig = fractional_delay(source_sig, delays[i], fs, kind='cubic')
        insert_start = start_sample
        insert_end = insert_start + len(delayed_sig)
        if insert_end > num_samples:
            delayed_sig = delayed_sig[:num_samples - insert_start]
            insert_end = num_samples
        recv[i, insert_start:insert_end] += delayed_sig

    snr_db = 10.0
    signal_power = np.mean(source_sig**2)
    noise_power = signal_power / (10**(snr_db/10))
    noise = np.sqrt(noise_power) * np.random.randn(*recv.shape)
    recv_noisy = recv + noise

    tdoas = []
    cc_plots = []
    pairs = []
    max_tau = 0.01
    interp = 8
    ref = recv_noisy[0]
    for i in range(1, len(mics)):
        tau, cc, shift_times = gcc_phat(ref, recv_noisy[i], fs, max_tau=max_tau, interp=interp)
        if use_parabolic_refinement:
            peak_idx = int(np.argmax(np.abs(cc)))
            refined_idx = parabolic_peak(cc, peak_idx)
            center = (len(cc)-1) // 2
            shift_samples_refined = refined_idx - center
            tau = float(shift_samples_refined / interp / fs)
        tdoas.append(tau)
        cc_plots.append((cc, shift_times))
        pairs.append((0, i))

    tdoas = np.array(tdoas)

    est_pos_ls = tdoa_ls_position(mics, tdoas, c=c)

    if refine_nonlinear:
        est_pos = tdoa_nonlinear_refine(mics, tdoas, c=c, x0=est_pos_ls)
    else:
        est_pos = est_pos_ls

    err = np.linalg.norm(est_pos - src_true)

    print("True source position (m):", src_true)
    print("Estimated source position (m):", est_pos)
    print("Linear LS estimate (m):", est_pos_ls)
    print("Localization error (m):", err)
    print("Estimated TDOAs (s) relative to mic0:", tdoas)

    if plot:
        plt.figure(figsize=(6,6))
        plt.scatter(mics[:,0], mics[:,1], marker='o', s=80, label='mics')
        for idx, (mx,my) in enumerate(mics):
            plt.text(mx+0.005, my+0.005, f"M{idx}", fontsize=10)
        plt.scatter(src_true[0], src_true[1], marker='x', s=100, label='True')
        plt.scatter(est_pos[0], est_pos[1], marker='^', s=100, label='Est')
        plt.scatter(est_pos_ls[0], est_pos_ls[1], marker='s', s=80, label='Est_LS')
        plt.title("Microphone Array and Source (meters)")
        plt.xlabel("x (m)")
        plt.ylabel("y (m)")
        plt.axis('equal')
        plt.grid(True)
        plt.legend()
        plt.show()

        win_samples = int(0.08 * fs)
        win_start = start_sample - int(0.01*fs)
        if win_start < 0:
            win_start = 0
        win_end = win_start + win_samples
        fig, axs = plt.subplots(len(mics), 1, figsize=(8,6), sharex=True)
        for i in range(len(mics)):
            axs[i].plot(np.arange(win_start, win_end)/fs, recv_noisy[i, win_start:win_end])
            axs[i].set_ylabel(f"M{i}")
        axs[-1].set_xlabel("time (s)")
        plt.suptitle("Received noisy signals (short window)")
        plt.show()

        for idx, (cc, shift_times) in enumerate(cc_plots):
            plt.figure(figsize=(6,3))
            plt.plot(shift_times, cc)
            plt.axvline(tdoas[idx], linestyle='--', color='k', label=f"est tau={tdoas[idx]:.6f}s")
            plt.title(f"GCC-PHAT: mic0 vs mic{pairs[idx][1]}")
            plt.xlabel("lag (s)")
            plt.ylabel("cross-correlation")
            plt.xlim(-max_tau, max_tau)
            plt.grid(True)
            plt.legend()
            plt.show()

    return {
        'fs': fs,
        'mics': mics,
        'src_true': src_true,
        'est_pos': est_pos,
        'est_pos_ls': est_pos_ls,
        'tdoas': tdoas,
        'recv_noisy': recv_noisy
    }

if __name__ == "__main__":
    results = run_demo(plot=True, use_parabolic_refinement=True, refine_nonlinear=True)
