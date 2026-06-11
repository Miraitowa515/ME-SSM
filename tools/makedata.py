import os
import random
from PIL import Image

# 定义裁剪尺寸
crop_size = (400, 400)

# 定义SAR图像和光学图像文件夹路径
sar = '/home/xidian/ext/code/ww/CFEDA/OSdataset_train_test/512/test/sar/'
optical = '/home/xidian/ext/code/ww/CFEDA/OSdataset_train_test/512/test/opt/'

# 定义保存裁剪图像和信息的文件夹和文件路径
output_folder = '/home/xidian/ext/code/ww/CFEDA/OSdataset_train_test/512/test/sar_400/'
output_txt = '/home/xidian/ext/code/ww/CFEDA/OSdataset_train_test/512/test/annotations_400.txt'

# 创建保存结果的文件夹
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# sar_images = os.listdir(sar)
sar_images = sorted(os.listdir(sar))
# print(sar_images[0:10])
# optical_images = os.listdir(optical)
optical_images = sorted(os.listdir(optical))

# print(optical_images[0:10])
print(len(sar_images))
with open(output_txt, 'w') as f:
    for i in range(len(sar_images)):
        # 构建SAR图像和对应的光学图像路径
        # print(sar_images[i])
        sar_path = os.path.join(sar, sar_images[i])
        # optical_path = os.path.join(sar, optical_images[i])

        # print(sar_path)
        sar_img = Image.open(sar_path)
        sar_width,sar_height = sar_img.size
        # print(sar_width,sar_height)
        x = random.randint(0,sar_width-crop_size[0])
        y = random.randint(0,sar_height-crop_size[1])
        # print(x,y)
        cropped_sar = sar_img.crop((x, y, x + crop_size[0], y + crop_size[1]))

        output_path = os.path.join(output_folder, sar_images[i])
        # print(output_path)
        cropped_sar.save(output_path)
        # print(sar_images[i])
        # print(optical_images[i])
        # print(x,y)
        # 将图像信息写入txt文件
        f.write(f'{sar_images[i]} {optical_images[i]} {x} {y}\n')

print("make dataset done!")