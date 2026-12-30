"""Original variable-wise masked forecasting metrics."""
import torch

def compute_error(truth, pred_y, mask, func, reduce, norm_dict=None):
    if len(pred_y.shape) == 3:
        pred_y = pred_y.unsqueeze(dim=0)
    n_traj_samples, n_batch, n_tp, n_dim = pred_y.size()
    truth_repeated = truth.repeat(pred_y.size(0), 1, 1, 1)
    mask = mask.repeat(pred_y.size(0), 1, 1, 1)
    if func == 'MSE':
        error = (truth_repeated - pred_y) ** 2 * mask
    elif func == 'MAE':
        error = torch.abs(truth_repeated - pred_y) * mask
    elif func == 'MAPE':
        if norm_dict == None:
            mask = (truth_repeated != 0) * mask
            truth_div = truth_repeated + (truth_repeated == 0) * 1e-08
            error = torch.abs(truth_repeated - pred_y) / truth_div.abs() * mask
        else:
            data_max = norm_dict['data_max']
            data_min = norm_dict['data_min']
            truth_rescale = truth_repeated * (data_max - data_min) + data_min
            pred_y_rescale = pred_y * (data_max - data_min) + data_min
            mask = (truth_rescale != 0) * mask
            truth_rescale_div = truth_rescale + (truth_rescale == 0) * 1e-08
            error = torch.abs(truth_rescale - pred_y_rescale) / truth_rescale_div.abs() * mask
    else:
        raise Exception('Error function not specified')
    error_var_sum = error.reshape(-1, n_dim).sum(dim=0)
    mask_count = mask.reshape(-1, n_dim).sum(dim=0)
    if reduce == 'mean':
        error_var_avg = error_var_sum / (mask_count + 1e-08)
        n_avai_var = torch.count_nonzero(mask_count)
        error_avg = error_var_avg.sum() / n_avai_var
        return error_avg
    elif reduce == 'sum':
        return (error_var_sum, mask_count)
    else:
        raise Exception('Reduce argument not specified!')

def compute_all_losses(model, batch_dict):
    pred_y = model.forward(batch_dict['tp_to_predict'], batch_dict['observed_data'], batch_dict['observed_tp'], batch_dict['observed_mask'])
    mse = compute_error(batch_dict['data_to_predict'], pred_y, mask=batch_dict['mask_predicted_data'], func='MSE', reduce='mean')
    rmse = torch.sqrt(mse)
    mae = compute_error(batch_dict['data_to_predict'], pred_y, mask=batch_dict['mask_predicted_data'], func='MAE', reduce='mean')
    loss = mse
    results = {}
    results['loss'] = loss
    results['mse'] = mse.item()
    results['rmse'] = rmse.item()
    results['mae'] = mae.item()
    return results

def evaluation(model, dataloader, n_batches):
    if n_batches < 1:
        raise ValueError('Cannot evaluate an empty split')
    n_eval_samples = 0
    n_eval_samples_mape = 0
    total_results = {}
    total_results['loss'] = 0
    total_results['mse'] = 0
    total_results['mae'] = 0
    total_results['rmse'] = 0
    total_results['mape'] = 0
    for _ in range(n_batches):
        batch_dict = next(dataloader)
        pred_y = model.forecasting(batch_dict['tp_to_predict'], batch_dict['observed_data'], batch_dict['observed_tp'], batch_dict['observed_mask'])
        se_var_sum, mask_count = compute_error(batch_dict['data_to_predict'], pred_y, mask=batch_dict['mask_predicted_data'], func='MSE', reduce='sum')
        ae_var_sum, _ = compute_error(batch_dict['data_to_predict'], pred_y, mask=batch_dict['mask_predicted_data'], func='MAE', reduce='sum')
        ape_var_sum, mask_count_mape = compute_error(batch_dict['data_to_predict'], pred_y, mask=batch_dict['mask_predicted_data'], func='MAPE', reduce='sum')
        total_results['loss'] += se_var_sum
        total_results['mse'] += se_var_sum
        total_results['mae'] += ae_var_sum
        total_results['mape'] += ape_var_sum
        n_eval_samples += mask_count
        n_eval_samples_mape += mask_count_mape
    n_avai_var = torch.count_nonzero(n_eval_samples)
    n_avai_var_mape = torch.count_nonzero(n_eval_samples_mape)
    total_results['loss'] = (total_results['loss'] / (n_eval_samples + 1e-08)).sum() / n_avai_var
    total_results['mse'] = (total_results['mse'] / (n_eval_samples + 1e-08)).sum() / n_avai_var
    total_results['mae'] = (total_results['mae'] / (n_eval_samples + 1e-08)).sum() / n_avai_var
    total_results['rmse'] = torch.sqrt(total_results['mse'])
    total_results['mape'] = (total_results['mape'] / (n_eval_samples_mape + 1e-08)).sum() / n_avai_var_mape.clamp_min(1)
    for key, var in total_results.items():
        if isinstance(var, torch.Tensor):
            var = var.item()
        total_results[key] = var
    return total_results
