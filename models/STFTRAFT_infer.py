import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.STFT_Retrieval_infer import STFT1RetrievalToolCI
# from layers.STFT_Retrieval import 


class Model(nn.Module):
    """
    Paper link: https://arxiv.org/pdf/2205.13504.pdf
    """

    def __init__(self, configs, individual=False):
        """
        individual: Bool, whether shared model among different variates.
        """
        super(Model, self).__init__()
        self.device = torch.device(f'cuda:{configs.gpu}')
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        if self.task_name == 'classification' or self.task_name == 'anomaly_detection' or self.task_name == 'imputation':
            self.pred_len = configs.seq_len
        else:
            self.pred_len = configs.pred_len

        self.channels = configs.enc_in
 
        self.linear_x = nn.Linear(self.seq_len, self.pred_len)
        
        self.n_period = configs.n_period
        self.topm = configs.topm
        if configs.channel_independence:
            self.rt = STFT1RetrievalToolCI(
                args=configs,
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                channels=self.channels,
                n_period=self.n_period,
                topm=self.topm,
            )
        else:
            self.rt = STFT1RetrievalToolCI(
                args=configs,
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                channels=self.channels,
                n_period=self.n_period,
                topm=self.topm,
            )
        
        self.period_num = self.rt.period_num[-1 * self.n_period:]
        
        module_list = [
            nn.Linear(self.pred_len // g, self.pred_len)
            for g in self.period_num
        ]
        self.retrieval_pred = nn.ModuleList(module_list)
        self.linear_pred = nn.Linear(2 * self.pred_len, self.pred_len)
        self.args = configs
#         if self.task_name == 'classification':
#             self.projection = nn.Linear(
#                 configs.enc_in * configs.seq_len, configs.num_class)

    def prepare_dataset(self, train_data, valid_data, test_data):
        print('start prepare dataset')
        print('original train_data shape: ', len(train_data))
        self.rt.prepare_dataset(train_data)
        print('len of train_data: ', len(train_data))
        self.retrieval_dict = {}
        
        print('Doing Train Retrieval')
        train_rt, train_ranking_prob_list, y_data_all, train_x = self.rt.retrieve_all(train_data, train=True, device=self.device)

        print('Doing Valid Retrieval')
        valid_rt, valid_ranking_prob_list, y_data_all, valid_x = self.rt.retrieve_all(valid_data, train=False, device=self.device)

        print('Doing Test Retrieval')
        test_rt, test_ranking_prob_list, y_data_all, test_x = self.rt.retrieve_all(test_data, train=False, device=self.device)

        
        torch.cuda.empty_cache()
            
        self.retrieval_dict['train'] = train_rt.detach().to(self.device)
        self.retrieval_dict['valid'] = valid_rt.detach().to(self.device)
        self.retrieval_dict['test'] = test_rt.detach().to(self.device)

        # save train_ranking_prob_list and y_data_all to pkl
        save_dict = {
            'train_prob': train_ranking_prob_list,
            'valid_prob': valid_ranking_prob_list,
            'test_prob': test_ranking_prob_list,
            'train_x': train_x,
            'valid_x': valid_x,
            'test_x': test_x,
            'y': self.rt.train_data_all.cpu()
        }
        
        import pickle as pkl
        # retrieval_dict_path = f'{self.args.model_id}.pkl'
        # with open(retrieval_dict_path, 'wb') as f:
        #     pkl.dump(save_dict, f)

        del self.rt

        train_prob = save_dict['valid_prob'][0][0]
        train_x = save_dict['valid_x'][0]
        db = save_dict['y']
        train_prob = train_prob[:,:,0]
        train_x = train_x[:,:,0]
        db = db[:,:,0]


        id = 0
        id += 1
        prob = train_prob[id]
        query = train_x[id]
        indice = torch.argsort(prob)

        k = 1
        topk = torch.sort(prob, descending=True).indices[:k]
        # Example tensor: size [5, 720]
        y = db[topk][:,-96:]

        save = {
            'query': query,
            'retrieve': y[0]
        }
        retrieval_dict_path = f'{self.args.model_id}.pkl'
        with open(retrieval_dict_path, 'wb') as f:
            pkl.dump(save, f)
        # data.keys()
        #save retrieval_dict
        # import os
        # import pickle
        # retrieval_dict_path = os.path.join('train.pkl')
        # with open(retrieval_dict_path, 'wb') as f:
        #     pickle.dump(train_rt.to('cpu'), f)
        # retrieval_dict_path = os.path.join('valid.pkl')
        # with open(retrieval_dict_path, 'wb') as f:
        #     pickle.dump(valid_rt.to('cpu'), f)

        # retrieval_dict_path = os.path.join('valid_data_freqraft.pkl')
        # with open(retrieval_dict_path, 'wb') as f:
        #     pickle.dump(valid_probs, f)
        print('Dataset preparation completed')

    def encoder(self, x, index, mode):
        index = index.to(self.device)
        
        bsz, seq_len, channels = x.shape
        assert(seq_len == self.seq_len, channels == self.channels)
        
        x_offset = x[:, -1:, :].detach()
        x_norm = x - x_offset

        x_pred_from_x = self.linear_x(x_norm.permute(0, 2, 1)).permute(0, 2, 1) # B, P, C

        
        # print('self.retrieval_dict[mode]:', self.retrieval_dict[mode].device)
        # print('index:', index.device)

        pred_from_retrieval = self.retrieval_dict[mode][:, index] # G, B, P, C
        pred_from_retrieval = pred_from_retrieval.to(self.device)
        
        retrieval_pred_list = []
        
        # Compress repeating dimensions
        for i, pr in enumerate(pred_from_retrieval):
            # print('pr.shape: ', pr.shape)
            # print('bsz, self.pred_len, channels: ', (pr.shape[0], self.pred_len, channels))
            assert((bsz, self.pred_len, channels) == pr.shape), f"Shape mismatch: expected {(bsz, self.pred_len, channels)}, got {pr.shape}"
            g = self.period_num[i]
            pr = pr.reshape(bsz, self.pred_len // g, g, channels)
            pr = pr[:, :, 0, :]
            # print('pr: ', pr.shape)
            # print('x_offset: ', x_offset.shape)
            # pr  = torch.cat([x_offset, pr], dim=1)
            pr = self.retrieval_pred[i](pr.permute(0, 2, 1)).permute(0, 2, 1)

            pr = pr.reshape(bsz, self.pred_len, self.channels)
            retrieval_pred_list.append(pr)

        retrieval_pred_list = torch.stack(retrieval_pred_list, dim=1)
        retrieval_pred_list = retrieval_pred_list.sum(dim=1)

        
        pred = torch.cat([x_pred_from_x, retrieval_pred_list], dim=1)
        pred = self.linear_pred(pred.permute(0, 2, 1)).permute(0, 2, 1).reshape(bsz, self.pred_len, self.channels)
        
        pred = pred + x_offset
        
        return pred

    def forecast(self, x_enc, index, mode):
        # Encoder
        return self.encoder(x_enc, index, mode)

    def imputation(self, x_enc, index, mode):
        # Encoder
        return self.encoder(x_enc, index, mode)

    def anomaly_detection(self, x_enc, index, mode):
        # Encoder
        return self.encoder(x_enc, index, mode)

    def classification(self, x_enc, index, mode):
        # Encoder
        enc_out = self.encoder(x_enc, index, mode)
        # Output
        # (batch_size, seq_length * d_model)
        output = enc_out.reshape(enc_out.shape[0], -1)
        # (batch_size, num_classes)
        output = self.projection(output)
        return output

    def forward(self, x_enc, index, mode='train'):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, index, mode)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        if self.task_name == 'imputation':
            dec_out = self.imputation(x_enc, index, mode)
            return dec_out  # [B, L, D]
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc, index, mode)
            return dec_out  # [B, L, D]
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc, index, mode)
            return dec_out  # [B, N]
        return None
