%% MIMO BER Simulation: 2x2, 4x4, 8x8 under Spatial Correlation
clear; clc; close all;

%% 1. Simulation Parameters
SNR_dB = 0:2:20;           % SNR range in dB
SNR_linear = 10.^(SNR_dB/10);
M = 4;                     % Modulation order (4-QPSK)
k = log2(M);               % Bits per symbol (2)
numBitsPerSNR = 1e5;       % Total bits to transmit per SNR point

% Antenna Configurations [Tx, Rx]
MIMO_configs = [2 2; 4 4; 8 8];

% Spatial Correlation Coefficients (0 = uncorrelated, 1 = fully correlated)
alpha_tx = 0.3;            % Tx Correlation coefficient
beta_rx  = 0.3;            % Rx Correlation coefficient

%% 2. Main Simulation Loop
ber_results = zeros(length(SNR_dB), size(MIMO_configs, 1));

for cfg_idx = 1:size(MIMO_configs, 1)
    Nt = MIMO_configs(cfg_idx, 1);
    Nr = MIMO_configs(cfg_idx, 2);

    % Spatial Correlation Matrices (Exponential Correlation Model)
    R_tx = alpha_tx.^abs((0:Nt-1)' - (0:Nt-1));
    R_rx = beta_rx.^abs((0:Nr-1)' - (0:Nr-1));

    % Matrix Square Roots for Coloration
    R_tx_sqrt = sqrtm(R_tx);
    R_rx_sqrt = sqrtm(R_rx);

    fprintf('Simulating %dx%d MIMO...\n', Nt, Nr);

    for snr_idx = 1:length(SNR_dB)
        snr = SNR_linear(snr_idx);
        noise_var = 1 / snr;

        total_bit_errors = 0;
        total_bits_sent = 0;

        while total_bits_sent < numBitsPerSNR
            % --- Transmitter ---
            % Generate random bits
            bits = randi([0 1], Nt * k, 1);

            % Base MATLAB QPSK Modulation (No Communications Toolbox required)
            % Group bits into pairs [b0, b1] -> (+-1 +- 1i) / sqrt(2)
            b0 = 2 * bits(1:2:end) - 1;
            b1 = 2 * bits(2:2:end) - 1;
            symbols_in = (b0 + 1i * b1) / sqrt(2);

            % --- Channel ---
            % Uncorrelated Rayleigh Fading Channel Matrix (Nr x Nt)
            H_uncorr = (randn(Nr, Nt) + 1i*randn(Nr, Nt)) / sqrt(2);

            % Correlated Rayleigh Channel Matrix (Kronecker Model)
            H = R_rx_sqrt * H_uncorr * R_tx_sqrt;

            % Additive White Gaussian Noise (AWGN)
            noise = (randn(Nr, 1) + 1i*randn(Nr, 1)) * sqrt(noise_var / 2);

            % Received Signal
            y = H * symbols_in + noise;

            % --- Receiver (Zero-Forcing Equalization) ---
            H_pseudo = pinv(H);
            symbols_est = H_pseudo * y;

            % Base MATLAB QPSK Demodulation
            bits_out = zeros(Nt * k, 1);
            bits_out(1:2:end) = real(symbols_est) > 0;
            bits_out(2:2:end) = imag(symbols_est) > 0;

            % Count Errors
            bit_errors = sum(bits ~= bits_out);
            total_bit_errors = total_bit_errors + bit_errors;
            total_bits_sent = total_bits_sent + length(bits);
        end

        ber_results(snr_idx, cfg_idx) = total_bit_errors / total_bits_sent;
    end
end

%% 3. Plotting Results
figure('Name', 'MIMO BER Performance Comparison');
semilogy(SNR_dB, ber_results(:,1), '-o', 'LineWidth', 2, 'DisplayName', '2x2 MIMO');
hold on;
semilogy(SNR_dB, ber_results(:,2), '-s', 'LineWidth', 2, 'DisplayName', '4x4 MIMO');
semilogy(SNR_dB, ber_results(:,3), '-d', 'LineWidth', 2, 'DisplayName', '8x8 MIMO');
grid on;

xlabel('SNR (dB)');
ylabel('Bit Error Rate (BER)');
title(sprintf('MIMO BER Performance (QPSK, \\alpha_{tx}=%.1f, \\beta_{rx}=%.1f)', alpha_tx, beta_rx));
legend('Location', 'northeast');
ylim([1e-5 1]);