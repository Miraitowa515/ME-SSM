# Copyright 2019-present NAVER Corp.
# CC BY-NC-SA 3.0
# Available only for non-commercial use

import os, pdb
import torch
torch.set_num_threads(1)
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import cv2
from tools import common
import torchvision.transforms as transforms
import torch.nn as nn
import logging
from tqdm import tqdm
import shutil
from nets.Model import ME_SSM_Model
import random
import argparse
# os.environ["CUDA_VISIBLE_DEVICES"] = "2"
random.seed(0)
torch.manual_seed(0)
np.random.seed(0)
torch.cuda.manual_seed(0)
torch.backends.cudnn.deterministic = True

def style_transfer(source_image, target_image, beta=0.005):
    h, w = source_image.shape
    out = []
    source_image_f = np.fft.fft2(source_image)
    source_image_fshift = np.fft.fftshift(source_image_f)
    target_image_f = np.fft.fft2(target_image)
    target_image_fshift = np.fft.fftshift(target_image_f)
    change_lenth = int(h * beta)
    source_image_fshift[int(h / 2) - change_lenth:int(h / 2) + change_lenth,
    int(h / 2) - change_lenth:int(h / 2) + change_lenth] = target_image_fshift[
                                                           int(h / 2) - change_lenth:int(h / 2) + change_lenth,
                                                           int(h / 2) - change_lenth:int(h / 2) + change_lenth]
    source_image_ifshift = np.fft.ifftshift(source_image_fshift)
    source_image_if = np.fft.ifft2(source_image_ifshift)
    source_image_if = np.abs(source_image_if)

    source_image_if[source_image_if > 255] = np.max(source_image)
    out = np.array(source_image_if)
    out = out.astype(np.uint8)

    return out


class CosimLoss_hard_mine (nn.Module):
    
    def __init__(self):
        nn.Module.__init__(self)
        self.sigma = torch.tensor(1).cuda()
        self.g = self.create_gaosi(self.sigma)

    def extract_patches(self,  sal, h):
        patches_fun = nn.Unfold(h, padding=0, stride=1)
        patches = patches_fun(sal).transpose(1, 2)
        patches = F.normalize(patches, p=2, dim=2) # norm
        return patches

    def compute_sim_new(self, sar, vis):
        b, c, h, w = sar.shape
        sar = sar.reshape(b * c, 1, h, w)
        vis = vis.reshape(1, b * c, vis.shape[2], vis.shape[3])
        # 计算相似度
        feature = F.conv2d(vis, sar, groups=b * c).view(b, c, -1).sum(dim=1)
        # 归一化
        norm_weight = sar.new_full(sar.size(), 1)
        sar_norm = F.conv2d((sar ** 2).transpose(1, 0), norm_weight, groups=b * c).view(b, c, -1).sum(dim=1)
        vis_norm = F.conv2d((vis ** 2), norm_weight, groups=b * c).view(b, c, -1).sum(dim=1)
        
        feature = feature / (sar_norm ** 0.5)
        feature = feature / (vis_norm ** 0.5)
        
        return feature.view(b, -1)
    
    def create_gaosi(self, sigma):
        tmp_size = sigma * 3
        size = 2 * tmp_size + 1
        x = torch.arange(0., size, 1).cuda()
        y = x.unsqueeze(1).cuda()
        x0 = y0 = size // 2
        g = torch.exp(- ((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma ** 2))

        return g

    def generate_gaosi_gt(self, gt, out_size):
        target = torch.zeros(out_size, out_size).cuda()
        target2 = torch.zeros(out_size, out_size).cuda()

        tmp_size = self.sigma * 3                    # 3 

        mu_x = gt[0]
        mu_y = gt[1]

        ul = [mu_x - tmp_size, mu_y - tmp_size]
        br = [mu_x + tmp_size + 1, mu_y + tmp_size + 1]

        bd = torch.tensor(0).cuda()
        bd_max = torch.tensor(target.shape[0]).cuda()

        g_x = torch.max(bd, -ul[0]), torch.min(br[0], bd_max) - ul[0]
        g_y = torch.max(bd, -ul[1]), torch.min(br[1], bd_max) - ul[1]

        img_x = torch.max(bd, ul[0]), torch.min(br[0], bd_max)
        img_y = torch.max(bd, ul[1]), torch.min(br[1], bd_max)

        target[img_y[0]:img_y[1], img_x[0]:img_x[1]] = self.g[g_y[0]:g_y[1], g_x[0]:g_x[1]]  # (5, 5)
        target2[img_y[0]:img_y[1], img_x[0]:img_x[1]] = 1

        return target, target2
    
    def corr(self,feature):
        b, c, h, w = feature.shape 
        feature = feature.view(b, c, -1)
        feature_mean = torch.mean(feature, dim=2, keepdim=True)
        feature = feature - feature_mean
        # 计算协方差矩阵
        covariance_matrix = torch.bmm(feature, feature.transpose(1, 2)) / (h * w)
        # 计算协方差矩阵的对角线元素
        diag_elements = torch.diagonal(covariance_matrix, dim1=1, dim2=2)
        off_diag_elements = covariance_matrix - torch.diag_embed(diag_elements)
        corr = torch.mean(off_diag_elements ** 2)
        return corr
    
    def forward(self, sar, vis, target, batch_idx):
        b, c, h, w = sar.shape          #h=512
        _, _, vis_h, vis_w = vis.shape      #vis_h=800

        out_size = vis_h - h + 1

        feature = self.compute_sim_new(sar, vis)

        Gt = torch.empty(0, feature.shape[1]).cuda()
        k = 0
        l_contrastive = 0.
        for cur in target:
            #cur:[x_label/4,y_label/4],out_size = 289
            gt, gt2 = self.generate_gaosi_gt(cur, out_size)

            #res:一个[1,289*289]的矩阵
            res = gt.reshape(1,-1)
            index = gt2.reshape(-1)==1
            #feature：[b,289]对feature的第一个数据矩阵对应index
            #pos从feature批次第一个样本中提取index对应的特征作为正样本，pos:[1,25]
            pos = feature[k][index].clone()
            #neg从第一个样本复制所有特征作为负样本,填充值为-10
            neg = feature[k].clone()
            neg[index] = -10
            #用于取张量neg中的topk最大/最小值（默认最大值）,k=pos.shape[0]=1
            neg, _ = torch.topk(neg,pos.shape[0])
            l_contrastive += torch.mean((neg+1)**2)+torch.mean((1-pos)**2)
            k += 1
            Gt = torch.cat((Gt, res),dim=0)

        res = torch.topk(Gt, k=9, dim=1, largest=True, sorted=True)
        #利用topk运算结果的索引,从原始特征 feature 中抽取对应的元素
        pre_topk = torch.gather(feature, dim=1, index=res.indices)
        # 三元组损失
        l_triplet = torch.sum(torch.pow(((2.0 * res.values) - (pre_topk + 1)), 2), dim=1)
        l_triplet = torch.mean(l_triplet)

        # maximize local peakiness
        l_peakiness = (torch.max(feature+1, dim=1).values) - (torch.mean(feature+1, dim=1))
        l_peakiness = 2.0 - torch.mean(l_peakiness)

        loss = l_contrastive + l_peakiness + l_triplet
        return loss, l_contrastive, l_peakiness, l_triplet

class CosimLosstest (nn.Module):
    
    def __init__(self):
        nn.Module.__init__(self)
        # (kernerl_size: 128)
        #self.patches = nn.Unfold(128, padding=0, stride=1) # n, ch*k*k, number
        
    def extract_patches(self,  sal, h):
        patches_fun = nn.Unfold(h, padding=0, stride=1)
        patches = patches_fun(sal).transpose(1, 2)
        patches = F.normalize(patches, p=2, dim=2) # norm : patch/per 
        return patches
    
    def compute_sim_new(self, sar, vis):
        b, c, h, w = sar.shape
        sar = sar.view(b * c, 1, h, w)
        vis = vis.view(1, b * c, vis.shape[2], vis.shape[3])
        
        # 计算相似度
        feature = F.conv2d(vis, sar, groups=b * c).view(b, c, -1).sum(dim=1)
        
        # 归一化
        norm_weight = sar.new_full(sar.size(), 1)
        sar_norm = F.conv2d((sar ** 2).transpose(1, 0), norm_weight, groups=b * c).view(b, c, -1).sum(dim=1)
        vis_norm = F.conv2d((vis ** 2), norm_weight, groups=b * c).view(b, c, -1).sum(dim=1)
        
        feature = feature / (sar_norm ** 0.5)
        feature = feature / (vis_norm ** 0.5)
        
        return feature.view(b, -1)
        
    def forward(self, sar, vis):
        b, c, h, w = sar.shape
        # name=name[0]
        # patches_sar = self.extract_patches( sar, h)        # (b, 1, h*w)
        # patches_vis = self.extract_patches( vis, h)        # (b,289*289, h*w)
        # feature = torch.bmm(patches_vis, patches_sar.transpose(1,2)).squeeze(2)  # (n, 289*289)
        
        feature = self.compute_sim_new(sar, vis)
        zb = torch.argmax(feature, 1).unsqueeze(1)#.to(torch.float)  # (n,1)
        
        row = zb // (vis.shape[2] - sar.shape[2] + 1)

        col = zb % (vis.shape[2] - sar.shape[2] + 1)
        

        out = torch.cat((col,row),1)
        out = out.to(torch.float)

        return out


def initLogging(logFilename='record.log'):
  """Init for logging
  """
  logging.basicConfig(
                    level    = logging.DEBUG,
                    format='%(asctime)s-%(levelname)s-%(message)s',
                    datefmt  = '%y-%m-%d %H:%M',
                    filename = logFilename,
                    filemode = 'a')
  console = logging.StreamHandler()
  console.setLevel(logging.INFO)
  formatter = logging.Formatter('%(asctime)s-%(levelname)s-%(message)s')
  console.setFormatter(formatter)
  logging.getLogger('').addHandler(console)

default_net = "Quad_L2Net_ConfCFS_ybw()"


def threaded_loader( loader, iscuda, threads, batch_size=1, shuffle=True):
    """ Get a data loader, given the dataset and some parameters.
    
    Parameters
    ----------
    loader : object[i] returns the i-th training example.
    
    iscuda : bool
        
    batch_size : int
    
    threads : int
    
    shuffle : int
    
    Returns
    -------
        a multi-threaded pytorch loader.
    """
    return torch.utils.data.DataLoader(
        loader,
        batch_size = batch_size,
        shuffle = shuffle,
        sampler = None,
        num_workers = threads,
        pin_memory = iscuda,
        collate_fn=collate)
    
def collate(batch, _use_shared_memory=True):
    """Puts each data field into a tensor with outer dimension batch size.
    Copied from https://github.com/pytorch in torch/utils/data/_utils/collate.py
    """
    import re
    error_msg = "batch must contain tensors, numbers, dicts or lists; found {}"
    elem_type = type(batch[0])
    if isinstance(batch[0], torch.Tensor):
        out = None
        if _use_shared_memory:
            # If we're in a background process, concatenate directly into a
            # shared memory tensor to avoid an extra copy
            numel = sum([x.numel() for x in batch])
            storage = batch[0].storage()._new_shared(numel)
            out = batch[0].new(storage)
        return torch.stack(batch, 0, out=out)
    elif elem_type.__module__ == 'numpy' and elem_type.__name__ != 'str_' \
            and elem_type.__name__ != 'string_':
        elem = batch[0]
        assert elem_type.__name__ == 'ndarray'
        # array of string classes and object
        if re.search('[SaUO]', elem.dtype.str) is not None:
            raise TypeError(error_msg.format(elem.dtype))
        batch = [torch.from_numpy(b) for b in batch]
        try:
            return torch.stack(batch, 0)
        except RuntimeError:
            return batch
    elif batch[0] is None:
        return list(batch)
    elif isinstance(batch[0], int):
        return torch.LongTensor(batch)
    elif isinstance(batch[0], float):
        return torch.DoubleTensor(batch)
    elif isinstance(batch[0], str):
        return batch
    elif isinstance(batch[0], dict):
        return {key: collate([d[key] for d in batch]) for key in batch[0]}
    elif isinstance(batch[0], (tuple,list)):
        transposed = zip(*batch)
        return [collate(samples) for samples in transposed]

    raise TypeError((error_msg.format(type(batch[0]))))




def train(train_loader, model, optimizer, epoch, logger):
        
    model.train()
    logger.info('the lr of cur epoch is {} '.format(optimizer.state_dict()['param_groups'][0]['lr']))
    criterion = CosimLoss_hard_mine().cuda() 
    pbar = tqdm(enumerate(train_loader))
    for batch_idx, data in pbar:
        sar_data, vis_data, target, _, name = data
        #sar_data_img,vis_data_img,[x_label/4,y_label/4],[x_label,y_label],sar_name
        if args.cuda:
            sar_data, vis_data  = sar_data.cuda(), vis_data.cuda()
            out_a,out_p= model(sar_data,vis_data)
            target = target.cuda()

        loss, loss_contrastive,loss_peakiness,loss_triplet = criterion(out_a, out_p, target, batch_idx)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch_idx % args.log_interval == 0:                 
            logger.info('Train Epoch: {:2d} [{:7d}/{:7d} ({:2.0f}%)]\tLoss: {:1.6f}\tLoss_contrastive: {:1.6f}\tLoss_peakiness: {:1.6f}\tLoss_triplet: {:1.6f}'.format(
                    epoch, batch_idx * len(sar_data), len(train_loader.dataset),
                    100. * batch_idx / len(train_loader),
                    loss.item(), loss_contrastive.item(), loss_peakiness.item(), loss_triplet.item()) )

def test(test_loader, model,  epoch, logger, test_loader_length):
        
    model.eval()
    total_loss = []
    number_1 = 0
    number_2 = 0
    number_3 = 0
    number_4 = 0
    number_5 = 0
    criterion = CosimLosstest().cuda()
    pbar = tqdm(enumerate(test_loader))
    with torch.no_grad():        
        for batch_idx, data in pbar:
            #=sar_data_img,vis_data_img,[x_label/4,y_label/4],[x_label,y_label],sar_name                
            sar_data, vis_data,sar_data_, vis_data_, _, target, _  = data                        
            if args.cuda:
                sar_data, vis_data  = sar_data.cuda(), vis_data.cuda()
                
                # out_a = model(sar_data)
                # out_p = model(vis_data)
                out_a,out_p = model(sar_data,vis_data)
                target = target.cuda()
            
            out = criterion(out_a, out_p)
            loss = torch.mean(torch.sqrt(torch.sum((out - target) ** 2, dim=1)))
            total_loss.append(loss.detach().cpu().numpy().reshape(-1,1))
            if loss.detach().cpu().numpy().reshape(-1,1) <= 5:
                number_5 +=1
            if loss.detach().cpu().numpy().reshape(-1,1) <= 4:
                number_4 +=1
            if loss.detach().cpu().numpy().reshape(-1,1) <= 3:
                number_3 +=1
            if loss.detach().cpu().numpy().reshape(-1,1) <= 2:
                number_2 +=1
            if loss.detach().cpu().numpy().reshape(-1,1) <= 1:
                number_1 +=1
        result = np.mean(np.array(total_loss))
        logger.info('total_testdata: {:2d}'.format(test_loader_length))
        logger.info('number_1 {:2d} number_2{:2d} number_3{:2d} number_4{:2d} number_5{:2d}'.format(number_1,number_2,number_3,number_4,number_5))
        logger.info('Test Epoch: {:2d}  Loss: {:1.6f} matching p1 {:1.6f} matching p2 {:1.6f} matching p3 {:1.6f} matching p4 {:1.6f} matching p5 {:1.6f}'.format(epoch,result,number_1/test_loader_length,number_2/test_loader_length,number_3/test_loader_length,number_4/test_loader_length,number_5/test_loader_length)) 

    return result, number_3/test_loader_length  
          



class OSDataset(torch.utils.data.Dataset):

    def __init__(self, train_path=None, transform_sar=None, transform_vis=None, label_path=None, train_data=None, *arg,
                 **kw):
        super(OSDataset, self).__init__()

        self.transform_sar = transform_sar
        self.transform_vis = transform_vis
        self.label_path = label_path

        sar_dir="/data1/ww/CFEDANet/OSdataset_train_test/256/train/sar_192/"
        opt_dir="/data1/ww/CFEDANet/OSdataset_train_test/256/train/opt/"
        label_path = '/data1/ww/CFEDANet/OSdataset_train_test/256/train/annotations_192.txt'
        data_sar=os.listdir(sar_dir)
        data_opt=os.listdir(opt_dir)
        self.gt_train={}
        self.train_data=[]

        # 打开文件并逐行读取
        with open(label_path, 'r') as file:
            for line in file:
                # 去掉行尾的换行符
                line = line.strip()

                # 将行拆分为标签
                labels = line.split()
                i=labels[0]
                self.gt_train[i] = [eval(labels[2]), eval(labels[3])]

        for cur in data_sar:
            sar_name=cur
            vis_name=sar_name.replace('sar','opt')
            key=sar_name
            #sar_file:'/data1/ww/FDANet/data/OSdataset/train/sar_512/sar1.png'
            #vis_file:'/data1/ww/FDANet/data/OSdataset/train/opt_800/opt1.png'
            sar_file=sar_dir+sar_name
            vis_file=opt_dir+vis_name
            self.train_data.append([sar_file, vis_file, self.gt_train[key], sar_name])


    def __getitem__(self, index):
        def transform_img_sar(img):
            if self.transform_sar is not None:
                img = self.transform_sar(img)
            return img

        def transform_img_vis(img):
            if self.transform_vis is not None:
                img = self.transform_vis(img)
            return img
        # print(self.train_data[index])
        sar_file, vis_file, cur_label, name = self.train_data[index]

        sar_data = cv2.imread(sar_file, 0)  # 512，得到灰度图
        vis_data = cv2.imread(vis_file, 0)  # 800

        # #随机FFT
        # if np.random.random() < 0.5:
        #     vis_data = style_transfer_mix(vis_data, cv2.resize(sar_data, vis_data.shape))
        # else:
        #     sar_data = style_transfer_mix(sar_data, cv2.resize(vis_data, sar_data.shape))

        sar_data = transform_img_sar(sar_data.astype(np.uint8))
        vis_data = transform_img_vis(vis_data.astype(np.uint8))

        x, y = int(round(cur_label[0])), int(round(cur_label[1]))
        zb = torch.tensor(np.array([x, y]))

        return sar_data, vis_data, zb, torch.tensor(cur_label), name

    def __len__(self):

        return len(self.train_data)


class OSDataset_test(torch.utils.data.Dataset):

    def __init__(self, val_path=None, transform_sar=None, transform_vis=None, label_path=None, val_data=None, *arg,
                 **kw):
        super(OSDataset_test, self).__init__()

        self.transform_sar = transform_sar
        self.transform_vis = transform_vis
        self.label_path = label_path
        # self.gt = {}
        sar_dir="/data1/ww/CFEDANet/OSdataset_train_test/256/test/sar_192/"
        opt_dir="/data1/ww/CFEDANet/OSdataset_train_test/256/test/opt/"
        label_path = '/data1/ww/CFEDANet/OSdataset_train_test/256/test/annotations_192.txt'
        data_sar = os.listdir(sar_dir)
        data_opt = os.listdir(opt_dir)
        self.gt_val = {}
        self.val_data = []

        # 打开文件并逐行读取
        with open(label_path, 'r') as file:
            for line in file:
                # 去掉行尾的换行符
                line = line.strip()
                # 将行拆分为标签
                labels = line.split()
                i = labels[0]
                self.gt_val[i] = [eval(labels[2]), eval(labels[3])]

        for cur in data_sar:
            sar_name = cur
            vis_name = sar_name.replace('sar', 'opt')
            key = sar_name
            # sar_file:'/data1/ww/FDANet/data/OSdataset/train/sar_512/sar1.png'
            # vis_file:'/data1/ww/FDANet/data/OSdataset/train/opt_800/opt1.png'
            sar_file = sar_dir + sar_name
            vis_file = opt_dir + vis_name
            self.val_data.append([sar_file, vis_file, self.gt_val[key], sar_name])

    def __getitem__(self, index):
        def transform_img_sar(img):
            if self.transform_sar is not None:
                img = self.transform_sar(img)
            return img

        def transform_img_vis(img):
            if self.transform_vis is not None:
                img = self.transform_vis(img)
            return img

        sar_file, vis_file, cur_label, name = self.val_data[index]
        sar_data = cv2.imread(sar_file, 0)  # 512
        vis_data = cv2.imread(vis_file, 0)  # 800

        x, y = int(round(cur_label[0])), int(round(cur_label[1]))

        sar_data = transform_img_sar(sar_data.astype(np.uint8))

        vis_data = transform_img_vis(vis_data.astype(np.uint8))
        zb = torch.tensor(np.array([x, y]))

        return sar_data, vis_data,sar_data, vis_data, zb, torch.tensor(cur_label), name

    def __len__(self):

        return len(self.val_data)
    
if __name__ == '__main__':
    
    parser = argparse.ArgumentParser("Train 666")
    parser.add_argument("--save-path", type=str, required=False,default="./checkpoint/OS/OSdataset_256_192/MESSM_channel32", help='model save_path path')
    parser.add_argument("--epochs", type=int, default=10, help='number of training epochs') # 25
    parser.add_argument("--batch-size", "--bs", type=int, default=4, help="batch size")  # 8 
    parser.add_argument("--learning-rate", "--lr", type=str, default=5e-4)
    parser.add_argument("--weight-decay", "--wd", type=float, default=1e-4)
    parser.add_argument("--log_interval", type=int, default=200, help='pretrained model path')
    parser.add_argument("--threads", type=int, default=0, help='number of worker threads')
    parser.add_argument("--gpu", type=int, nargs='+', default=[7], help='-1 for CPU')

    parser.add_argument('--sar-mean-image', type=float, default=0.5,
                    help='mean of train dataset for normalization')
    parser.add_argument('--sar_std-image', type=float, default=0.5,
                    help='std of train dataset for normalization')
    
    parser.add_argument('--vis-mean-image', type=float, default=0.5,
                    help='mean of train dataset for normalization')
    parser.add_argument('--vis_std-image', type=float, default=0.5,
                    help='std of train dataset for normalizatVIS_SAR_Datasetion')
    
    args = parser.parse_args()
    print(args)
    
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
        print('makedirs is ok')
    initLogging(args.save_path + "/log_info.txt")
    iscuda = common.torch_set_gpu(args.gpu)
    logging.info('training arguments: %s',vars(args))
    args.cuda = torch.cuda.is_available()
    shutil.copyfile(os.path.basename(__file__), "{}/train.py".format(args.save_path))

    transform_sar = transforms.Compose([    
                                    transforms.ToTensor(),
                                    transforms.Normalize((args.sar_mean_image,), (args.sar_std_image,))
                                    ])
    transform_vis = transforms.Compose([   
                                    transforms.ToTensor(),
                                    transforms.Normalize((args.vis_mean_image,), (args.vis_std_image,))
                                    ])

    train_loader = threaded_loader(OSDataset(train_path='', \
                                             transform_sar=transform_sar, transform_vis=transform_vis, \
                                             label_path='', train_data=None), \
                                   iscuda, args.threads, args.batch_size, shuffle=True)
    logging.info("train_loader is ok")

    test_loader = threaded_loader(OSDataset_test(val_path='',\
                                transform_sar=transform_sar, transform_vis=transform_vis, \
                                label_path='', val_data=None), \
                                iscuda, args.threads, 1, shuffle=False)
    logging.info("test_loader is ok")

    train_loader_length = len(train_loader)
    logging.info("len(traindata): {:2d}".format(train_loader_length))
    test_loader_length = len(test_loader)
    logging.info("len(testdata): {:2d}".format(test_loader_length))

    net = ME_SSM_Model(n_channels=1,bilinear=True, out_channel=32)
    net = nn.DataParallel(net)
    net = net.cuda()

    # create optimizer

    optimizer = optim.AdamW([p for p in net.parameters() if p.requires_grad], 
                        lr=args.learning_rate, weight_decay=args.weight_decay)

    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[7,14],gamma = 0.1)   

    L2 = 1e4
    for epoch in range(1, 1 + args.epochs):
        #print(f'\n>> Starting epoch {epoch}...')
        
        train(train_loader, net, optimizer, epoch, logging)
        res,match_res = test(test_loader, net, epoch, logging, test_loader_length)

        try:
            os.stat('{}'.format(args.save_path))
        except:
            os.makedirs('{}'.format(args.save_path))

        torch.save({'epoch': epoch, 'state_dict': net.state_dict()},
                   '{}/checkpoint_e{}__testL2_{:.4f}_CMR3_{:.4f}.pth'.format(args.save_path, epoch, res, match_res))
        scheduler.step()

        if res<L2:
            torch.save({'epoch': epoch, 'state_dict': net.state_dict()},
                   '{}/best_e{}__testL2_{:.4f}_CMR3_{:.4f}.pth'.format(args.save_path, epoch, res, match_res))
            L2=res