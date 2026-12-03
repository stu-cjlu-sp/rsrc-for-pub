import torch
import numpy as np
from utils import calc_pd, calc_pfa


def evaluate(val_dataset, target_vocab_size, max_len, model, device):
    all_predictions = []
    all_cate_pred = []
    all_pd = []
    all_pfa = []
    all_cate_logits = []
    for inp_sentence, test_box, _ in val_dataset:
        encoder_input = inp_sentence.to(device)
        test_box = test_box.to(device)
        decoder_input = torch.zeros((encoder_input.size(0), max_len), dtype=torch.long).to(device)
        output = decoder_input
        # enc_padding_mask, combined_mask, dec_padding_mask = create_mask(encoder_input, output)
        # enc_padding_mask = enc_padding_mask.to(device)
        # combined_mask = combined_mask.to(device)
        # dec_padding_mask = dec_padding_mask.to(device)
        cate_pred, predictions, cate_logits = model(encoder_input,
                                            output,
                                            training=False)
        all_cate_logits.append(cate_logits.detach().cpu().numpy())
        predictions = torch.round(predictions * target_vocab_size).detach().cpu().numpy()
        cate_pred = torch.argmax(cate_pred, dim=-1).to(torch.int32).detach().cpu().numpy()
        for i in range(predictions.shape[0]):
            for j in range(1, predictions.shape[1]):
                if predictions[i, j, 0] < predictions[i, j - 1, 0] or predictions[i, j, 1] < predictions[i, j - 1, 1]:
                    predictions[i, j] = [0, 0]
        pd = calc_pd(predictions, test_box.cpu().numpy(), max_len)
        pfa = calc_pfa(predictions, test_box.cpu().numpy(), max_len)
        all_predictions.extend(predictions)
        all_cate_pred.extend(cate_pred)
        all_pd.append(pd)
        all_pfa.append(pfa)
    all_predictions = np.array(all_predictions)
    all_cate_pred = np.array(all_cate_pred)
    avg_pd = np.mean(all_pd)
    avg_pfa = np.mean(all_pfa)
    all_cate_logits = np.concatenate(all_cate_logits, axis=0)
    return all_predictions, all_cate_pred, avg_pd, avg_pfa, all_cate_logits