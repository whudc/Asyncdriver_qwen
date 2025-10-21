import openxlab
openxlab.login(ak="4yvmvngko2we5ddnq7g2", sk="j79l8pdarbkwzrqklpr1xe3mlk5g6jyvnxl3em4w") #进行登录，输入对应的AK/SK


from openxlab.dataset import get
get(dataset_repo='OpenDataLab/nuPlan-v1_dot_1', target_path='/data/DC/dataset/nuplan')  # 数据集下载
