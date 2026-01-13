# -*- coding: utf-8 -*-
"""
Created on Mon Aug  5 11:07:39 2019

@author: PC
"""

    
from torch.nn import Module, Sequential 
from torch.nn import Conv3d, ConvTranspose3d, BatchNorm3d, MaxPool3d, AvgPool1d
from torch.nn import ReLU, Sigmoid
from torch import nn
import torch

class Conv3D_Block(Module):
        
    def __init__(self, inp_feat, out_feat, kernel=3, stride=1, padding=1, residual=None):
        
        super(Conv3D_Block, self).__init__()

        self.conv1 = Sequential(
                        Conv3d(inp_feat, out_feat, kernel_size=kernel, 
                                    stride=stride, padding=padding, bias=True),
                        BatchNorm3d(out_feat),
                        ReLU())

        self.conv2 = Sequential(
                        Conv3d(out_feat, out_feat, kernel_size=kernel, 
                                    stride=stride, padding=padding, bias=True),
                        BatchNorm3d(out_feat),
                        ReLU())
        
        self.residual = residual

        if self.residual is not None:
            self.residual_upsampler = Conv3d(inp_feat, out_feat, kernel_size=1, bias=False)

    def forward(self, x):
        
        res = x

        if not self.residual:
            return self.conv2(self.conv1(x))
        else:
            return self.conv2(self.conv1(x)) + self.residual_upsampler(res)

def Maxpool3D_Block():
    
    pool = MaxPool3d(kernel_size=2, stride=2, padding=0)
    
    return pool       
        
class Deconv3D_Block(Module):
    
    def __init__(self, inp_feat, out_feat, kernel=4, stride=2, padding=1):
        
        super(Deconv3D_Block, self).__init__()
        
        self.deconv = Sequential(
                        ConvTranspose3d(inp_feat, out_feat, kernel_size=kernel, 
                                    stride=stride, padding=padding, output_padding=0, bias=True),
                        BatchNorm3d(out_feat),
                        ReLU())
    
    def forward(self, x):
        
        return self.deconv(x)

class ClassifyNet(Module):
    def __init__(self, num_feat=[16, 32, 64, 96, 128], residual='conv'):
        super(ClassifyNet, self).__init__()

        # ------------- Encoder (和原来一样) -------------
        self.conv1 = Conv3D_Block(2, num_feat[0], residual=residual)
        self.pool1 = Maxpool3D_Block()
        self.conv2 = Conv3D_Block(num_feat[0], num_feat[1], residual=residual)
        self.pool2 = Maxpool3D_Block()
        self.conv3 = Conv3D_Block(num_feat[1], num_feat[2], residual=residual)
        self.pool3 = Maxpool3D_Block()
        self.conv4 = Conv3D_Block(num_feat[2], num_feat[3], residual=residual)
        self.pool4 = Maxpool3D_Block()
        self.conv5 = Conv3D_Block(num_feat[3], num_feat[4], residual=residual)
        self.conv6 = Conv3D_Block(num_feat[4], num_feat[4], residual=residual)

        self.drop3d = nn.Dropout3d(p=0.5, inplace=False)

        # --------- 图像特征分支：GAP + FC ---------
        # conv6 输出通道 = num_feat[4] = 128
        self.img_gap = nn.AdaptiveAvgPool3d(1)  # -> (B,128,1,1,1)
        self.img_fc = nn.Sequential(
            nn.Linear(num_feat[4], 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5)
        )

        # --------- Radiomics 特征分支：MLP ---------
        # 输入维度 1218，不要一层就压成 12 维，先扩一点再 shrink
        self.rad_mlp = nn.Sequential(
            nn.Linear(1218, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True)
        )

        # --------- 融合分支：concat -> FC -> 输出 ---------
        fusion_in_ch = 128 + 64  # 图像 128 + radiomics 64

        self.fusion_fc = nn.Sequential(
            nn.Linear(fusion_in_ch, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5)
        )

        self.classifier = nn.Linear(128, 2)

    def forward(self, x, row, mask):
        # -------- Radiomics 规范化：逐样本 z-score --------
        # row: (B, 1218)
        radio = row.cuda().float()
        mean_r = radio.mean(dim=1, keepdim=True)
        std_r = radio.std(dim=1, keepdim=True) + 1e-6
        radio = (radio - mean_r) / std_r  # zero-mean, unit-std per sample

        # -------- Encoder: CT + Mask --------
        x1 = torch.cat([x, mask], dim=1)  # (B, 2, D, H, W)

        down_1 = self.conv1(x1)
        pool_1 = self.pool1(down_1)

        down_2 = self.conv2(pool_1)
        pool_2 = self.pool2(down_2)

        down_3 = self.conv3(pool_2)
        pool_3 = self.pool3(down_3)

        down_4 = self.conv4(pool_3)
        pool_4 = self.pool4(down_4)

        down_5 = self.conv5(pool_4)
        conv_6 = self.conv6(down_5)
        conv_6 = self.drop3d(conv_6)

        # -------- 图像分支：GAP -> FC --------
        # conv_6: (B, 128, 4, 4, 4) -> GAP -> (B,128)
        img_feat = self.img_gap(conv_6).view(conv_6.size(0), -1)
        img_feat = self.img_fc(img_feat)  # -> (B,128)

        # -------- radiomics 分支：MLP --------
        rad_feat = self.rad_mlp(radio)    # -> (B,64)

        # -------- 融合 + 分类 --------
        fusion = torch.cat([img_feat, rad_feat], dim=1)  # (B,192)
        fusion = self.fusion_fc(fusion)                  # (B,128)
        out = self.classifier(fusion)                    # (B,2)

        return out

# class ClassifyNet(Module):
#     def __init__(self, num_feat=[16,32,64,96,128], residual='conv'):
#         super(ClassifyNet, self).__init__()
#
#         #Encoder process
#         self.conv1 = Conv3D_Block(2, num_feat[0], residual=residual)
#         self.pool1 = Maxpool3D_Block()
#         self.conv2 = Conv3D_Block(num_feat[0], num_feat[1], residual=residual)
#         self.pool2 = Maxpool3D_Block()
#         self.conv3 = Conv3D_Block(num_feat[1], num_feat[2], residual=residual)
#         self.pool3 = Maxpool3D_Block()
#         self.conv4 = Conv3D_Block(num_feat[2], num_feat[3], residual=residual)
#         self.pool4 = Maxpool3D_Block()
#         self.conv5 = Conv3D_Block(num_feat[3], num_feat[4], residual=residual)
#         self.conv6 = Conv3D_Block(num_feat[4], num_feat[4], residual=residual)
#         self.drop = nn.Dropout3d(p = 0.5, inplace = False)
#         self.fc1 = nn.Linear(128*4*4*4,128)
#         self.fc2 = nn.Linear(140,2)
#         self.fc3 = nn.Linear(1218, 12)
#         # self.fc4 = nn.Linear(128 * 4 * 4 * 4, 128)
#         self.Relu = nn.ReLU()
#
#
#     def forward(self, x, row, mask):
#         # print(x.shape)
#         radio = row.cuda()
#         # print(radio)
#         mean_X = torch.max(radio)  # 计算均值
#         std_X = torch.min(radio)  # 计算标准差
#         radio = (radio - std_X) / (mean_X-std_X)  # 计算Z得分规范化
#         # print('hh',mean_X,std_X)
#         # print(radio)
#         # print(x.shape,mask.shape)
#         x1 = torch.cat([x,mask],dim=1)
#         # print(x1.shape)
#         # print('row:', row, row.shape)
#         down_1 = self.conv1(x1)
#         # print(down_1.shape)
#         pool_1 = self.pool1(down_1)
#         # print(pool_1.shape)
#         down_2 = self.conv2(pool_1)
#         # print(down_2.shape)
#         pool_2 = self.pool2(down_2)
#         # print(pool_2.shape)
#         down_3 = self.conv3(pool_2)
#         # print(down_3.shape)
#         pool_3 = self.pool3(down_3)
#         # print(pool_3.shape)
#         down_4 = self.conv4(pool_3)
#         # print(down_4.shape)
#         pool_4 = self.pool4(down_4)
#         # print(pool_4.shape)
#         down_5 = self.conv5(pool_4)
#         # print(down_5.shape)
#         conv_6 = self.conv6(down_5)
#         # print(conv_6.shape)
#         conv_6 = self.drop(conv_6)
#         # print(conv_6.shape)
#         view1 = down_5.view(conv_6.size(0),-1)
#         # print(view1.shape)
#         fc1 = self.Relu(self.fc1(view1))
#         fc3 = self.Relu(self.fc3(radio))
#         # print('fc1', fc1.shape, fc3.shape)
#         # print('maxmin',torch.max(fc1),torch.min(fc1),torch.max(fc3),torch.min(fc3))
#         fc1 = torch.cat([fc1,fc3],dim=1)
#         # print('fc1', fc1.shape, fc3.shape)
#         out = self.fc2(fc1)
#
#         return out


class ClassifyNet_R(Module):
    def __init__(self, num_feat=[16, 32, 64, 96, 128], residual='conv'):
        super(ClassifyNet_R, self).__init__()

        # Encoder process
        self.conv1 = Conv3D_Block(1, num_feat[0], residual=residual)
        self.pool1 = Maxpool3D_Block()
        self.conv2 = Conv3D_Block(num_feat[0], num_feat[1], residual=residual)
        self.pool2 = Maxpool3D_Block()
        self.conv3 = Conv3D_Block(num_feat[1], num_feat[2], residual=residual)
        self.pool3 = Maxpool3D_Block()
        self.conv4 = Conv3D_Block(num_feat[2], num_feat[3], residual=residual)
        self.pool4 = Maxpool3D_Block()
        self.conv5 = Conv3D_Block(num_feat[3], num_feat[4], residual=residual)
        self.conv6 = Conv3D_Block(num_feat[4], num_feat[4], residual=residual)
        self.drop = nn.Dropout3d(p=0.5, inplace=False)
        self.fc1 = nn.Linear(128 * 4 * 4 * 4, 128)
        self.fc2 = nn.Linear(140, 2)
        self.fc3 = nn.Linear(1218, 12)
        # self.fc4 = nn.Linear(128 * 4 * 4 * 4, 128)
        self.Relu = nn.ReLU()

    def forward(self, x, row, mask):
        # print(x.shape)
        radio = row.cuda()
        # print(radio)
        mean_X = torch.max(radio)  # 计算均值
        std_X = torch.min(radio)  # 计算标准差
        radio = (radio - std_X) / (mean_X - std_X)  # 计算Z得分规范化
        # print('hh',mean_X,std_X)
        # print(radio)
        # print(x.shape,mask.shape)
        # x1 = torch.cat([x, mask], dim=1)
        # print(x1.shape)
        # print('row:', row, row.shape)
        down_1 = self.conv1(x)
        # print(down_1.shape)
        pool_1 = self.pool1(down_1)
        # print(pool_1.shape)
        down_2 = self.conv2(pool_1)
        # print(down_2.shape)
        pool_2 = self.pool2(down_2)
        # print(pool_2.shape)
        down_3 = self.conv3(pool_2)
        # print(down_3.shape)
        pool_3 = self.pool3(down_3)
        # print(pool_3.shape)
        down_4 = self.conv4(pool_3)
        # print(down_4.shape)
        pool_4 = self.pool4(down_4)
        # print(pool_4.shape)
        down_5 = self.conv5(pool_4)
        # print(down_5.shape)
        conv_6 = self.conv6(down_5)
        # print(conv_6.shape)
        conv_6 = self.drop(conv_6)
        # print(conv_6.shape)
        view1 = down_5.view(conv_6.size(0), -1)
        # print(view1.shape)
        fc1 = self.Relu(self.fc1(view1))
        fc3 = self.Relu(self.fc3(radio))
        # print('fc1', fc1.shape, fc3.shape)
        # print('maxmin',torch.max(fc1),torch.min(fc1),torch.max(fc3),torch.min(fc3))
        fc1 = torch.cat([fc1, fc3], dim=1)
        # print('fc1', fc1.shape, fc3.shape)
        out = self.fc2(fc1)

        return out
        
class ClassifyNet_M(Module):
    def __init__(self, num_feat=[16, 32, 64, 96, 128], residual='conv'):
        super(ClassifyNet_M, self).__init__()

        # Encoder process
        self.conv1 = Conv3D_Block(2, num_feat[0], residual=residual)
        self.pool1 = Maxpool3D_Block()
        self.conv2 = Conv3D_Block(num_feat[0], num_feat[1], residual=residual)
        self.pool2 = Maxpool3D_Block()
        self.conv3 = Conv3D_Block(num_feat[1], num_feat[2], residual=residual)
        self.pool3 = Maxpool3D_Block()
        self.conv4 = Conv3D_Block(num_feat[2], num_feat[3], residual=residual)
        self.pool4 = Maxpool3D_Block()
        self.conv5 = Conv3D_Block(num_feat[3], num_feat[4], residual=residual)
        self.conv6 = Conv3D_Block(num_feat[4], num_feat[4], residual=residual)
        self.drop = nn.Dropout3d(p=0.5, inplace=False)
        self.fc1 = nn.Linear(128 * 4 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 2)
        self.fc3 = nn.Linear(1218, 12)
        # self.fc4 = nn.Linear(128 * 4 * 4 * 4, 128)
        self.Relu = nn.ReLU()

    def forward(self, x, row, mask):
        # print(x.shape)
        # radio = row.cuda()
        # print(radio)
        # mean_X = torch.max(radio)  # 计算均值
        # std_X = torch.min(radio)  # 计算标准差
        # radio = (radio - std_X) / (mean_X - std_X)  # 计算Z得分规范化
        # print('hh',mean_X,std_X)
        # print(radio)
        # print(x.shape,mask.shape)
        x1 = torch.cat([x, mask], dim=1)
        # print(x1.shape)
        # print('row:', row, row.shape)
        down_1 = self.conv1(x1)
        # print(down_1.shape)
        pool_1 = self.pool1(down_1)
        # print(pool_1.shape)
        down_2 = self.conv2(pool_1)
        # print(down_2.shape)
        pool_2 = self.pool2(down_2)
        # print(pool_2.shape)
        down_3 = self.conv3(pool_2)
        # print(down_3.shape)
        pool_3 = self.pool3(down_3)
        # print(pool_3.shape)
        down_4 = self.conv4(pool_3)
        # print(down_4.shape)
        pool_4 = self.pool4(down_4)
        # print(pool_4.shape)
        down_5 = self.conv5(pool_4)
        # print(down_5.shape)
        conv_6 = self.conv6(down_5)
        # print(conv_6.shape)
        conv_6 = self.drop(conv_6)
        # print(conv_6.shape)
        view1 = down_5.view(conv_6.size(0), -1)
        # print(view1.shape)
        fc1 = self.Relu(self.fc1(view1))
        # fc3 = self.Relu(self.fc3(radio))
        # print('fc1', fc1.shape, fc3.shape)
        # print('maxmin',torch.max(fc1),torch.min(fc1),torch.max(fc3),torch.min(fc3))
        # fc1 = torch.cat([fc1, fc3], dim=1)
        # print('fc1', fc1.shape, fc3.shape)
        out = self.fc2(fc1)

        return out
        
class ClassifyNet_O(Module):
    def __init__(self, num_feat=[16, 32, 64, 96, 128], residual='conv'):
        super(ClassifyNet_O, self).__init__()

        # Encoder process
        self.conv1 = Conv3D_Block(1, num_feat[0], residual=residual)
        self.pool1 = Maxpool3D_Block()
        self.conv2 = Conv3D_Block(num_feat[0], num_feat[1], residual=residual)
        self.pool2 = Maxpool3D_Block()
        self.conv3 = Conv3D_Block(num_feat[1], num_feat[2], residual=residual)
        self.pool3 = Maxpool3D_Block()
        self.conv4 = Conv3D_Block(num_feat[2], num_feat[3], residual=residual)
        self.pool4 = Maxpool3D_Block()
        self.conv5 = Conv3D_Block(num_feat[3], num_feat[4], residual=residual)
        self.conv6 = Conv3D_Block(num_feat[4], num_feat[4], residual=residual)
        self.drop = nn.Dropout3d(p=0.5, inplace=False)
        self.fc1 = nn.Linear(128 * 4 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 2)
        self.fc3 = nn.Linear(1218, 12)
        # self.fc4 = nn.Linear(128 * 4 * 4 * 4, 128)
        self.Relu = nn.ReLU()

    def forward(self, x, row, mask):
        # print(x.shape)
        # radio = row.cuda()
        # print(radio)
        # mean_X = torch.max(radio)  # 计算均值
        # std_X = torch.min(radio)  # 计算标准差
        # radio = (radio - std_X) / (mean_X - std_X)  # 计算Z得分规范化
        # print('hh',mean_X,std_X)
        # print(radio)
        # print(x.shape,mask.shape)
        # x1 = torch.cat([x, mask], dim=1)
        # print(x1.shape)
        # print('row:', row, row.shape)
        down_1 = self.conv1(x)
        # print(down_1.shape)
        pool_1 = self.pool1(down_1)
        # print(pool_1.shape)
        down_2 = self.conv2(pool_1)
        # print(down_2.shape)
        pool_2 = self.pool2(down_2)
        # print(pool_2.shape)
        down_3 = self.conv3(pool_2)
        # print(down_3.shape)
        pool_3 = self.pool3(down_3)
        # print(pool_3.shape)
        down_4 = self.conv4(pool_3)
        # print(down_4.shape)
        pool_4 = self.pool4(down_4)
        # print(pool_4.shape)
        down_5 = self.conv5(pool_4)
        # print(down_5.shape)
        conv_6 = self.conv6(down_5)
        # print(conv_6.shape)
        conv_6 = self.drop(conv_6)
        # print(conv_6.shape)
        view1 = down_5.view(conv_6.size(0), -1)
        # print(view1.shape)
        fc1 = self.Relu(self.fc1(view1))
        # fc3 = self.Relu(self.fc3(radio))
        # print('fc1', fc1.shape, fc3.shape)
        # print('maxmin',torch.max(fc1),torch.min(fc1),torch.max(fc3),torch.min(fc3))
        # fc1 = torch.cat([fc1, fc3], dim=1)
        # print('fc1', fc1.shape, fc3.shape)
        out = self.fc2(fc1)

        return out