clear; clc; close all;
%%
snr_values = 10:-2:-16;
generation_path = 'C:\Users\';
data4 = load('C:\Users\');
data_original = data4.data;
label_cate_original = data4.label_cate;

for k = 1:length(snr_values)
    current_snr = snr_values(k);
    num_samples = 3600;
    data = zeros(num_samples, 1000, 2);
    label_box = zeros(num_samples, 4, 2);
    label_cate = zeros(num_samples, 4);
    
    for i = 1:num_samples
        num_signals = randi([1, 4]);
        indices = randperm(size(data_original, 1), num_signals);
        combined_signal = [];
        label_box(i,:,:) = 0;
        label_cate(i,:) = 0;
        
        for j = 1:num_signals
            signal = data_original(indices(j), :, :);
            signal = reshape(signal, [], 2);
            signal_len = size(signal, 1);
            
            if j == 1
                if num_signals == 1
                    max_front_padding = 1000 - signal_len;
                else
                    max_front_padding = min(150, 1000 - signal_len);
                end
                front_padding = randi([0, max_front_padding]);
                start_idx = front_padding + 1;
                end_idx = start_idx + signal_len - 1;
                combined_signal = [zeros(front_padding, 2); signal];
            else
                min_gap = 10;
                remaining_length = 1000 - size(combined_signal, 1);
                if remaining_length < min_gap + signal_len
                    break;
                end
                max_gap = remaining_length - signal_len;
                inter_padding = randi([min_gap, max_gap]);
                start_idx = size(combined_signal, 1) + inter_padding + 1;
                end_idx = start_idx + signal_len - 1;
                combined_signal = [combined_signal; zeros(inter_padding, 2); signal];
            end
            
            label_box(i, j, 1) = start_idx;
            label_box(i, j, 2) = end_idx;
            label_cate(i, j) = label_cate_original(indices(j));
        end
        
        if size(combined_signal, 1) < 1000
            combined_signal = [combined_signal; zeros(1000 - size(combined_signal, 1), 2)];
        end
        data(i, :, :) = combined_signal;
    end
    
    for i = 1:size(data, 1)
        x = squeeze(data(i,:,:));   % [1000,2] IQ
        signal_power = mean(x(:,1).^2 + x(:,2).^2);
        noise_power = signal_power / 10^(current_snr/10);
        noise = sqrt(noise_power/2) * randn(size(x));
        x_noisy = x + noise;
        data(i,:,:) = x_noisy;
    end
    
    snr = current_snr * ones(size(data, 1), 1);
    save(fullfile(generation_path, ['data_' num2str(k) '.mat']), 'data','snr');
    save(fullfile(generation_path, ['box_' num2str(k) '.mat']), 'label_box');
    save(fullfile(generation_path, ['cate_' num2str(k) '.mat']), 'label_cate');
end

data = [];
label_box = [];
label_cate = [];
snr = [];
for k = 1:length(snr_values)
    data_file_name = fullfile(generation_path, ['data_' num2str(k) '.mat']);
    box_file_name = fullfile(generation_path, ['box_' num2str(k) '.mat']);
    cate_file_name = fullfile(generation_path, ['cate_' num2str(k) '.mat']);
    data_all = load(data_file_name);
    data_original = data_all.data;
    snr_original = data_all.snr;
    box_data = load(box_file_name);
    label_box_original = box_data.label_box;
    cate_data = load(cate_file_name);
    label_cate_original = cate_data.label_cate;
    
    assert(size(data_original, 1) == 3600 && size(data_original, 2) == 1000 && size(data_original, 3) == 2, '信号形状不符合要求');
    assert(size(label_box_original, 1) == 3600 && size(label_box_original, 2) == 4 && size(label_box_original, 3) == 2, 'label_box 形状不符合要求');
    assert(size(label_cate_original, 1) == 3600 && size(label_cate_original, 2) == 4, 'label_cate 形状不符合要求');
    
    data = cat(1, data, data_original);
    snr = cat(1, snr, snr_original);
    label_box = cat(1, label_box, label_box_original);
    label_cate = cat(1, label_cate, label_cate_original);
end
final_save_path = 'C:\Users';
save(fullfile(final_save_path, 'signal.mat'), 'data','snr');
save(fullfile(final_save_path, 'label_box.mat'), 'label_box');
save(fullfile(final_save_path, 'label_cate.mat'), 'label_cate');
