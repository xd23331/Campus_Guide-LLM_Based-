# 第三方与许可

## 本项目源码

源码可供委托方按双方约定使用。本次整理不代替合同，也不自动授予开源许可。
尚未由权利人选择MIT、Apache-2.0等开源许可证，因此未擅自生成LICENSE。
如果要按开源项目公开发布，请权利人先确认代码权属并选择许可证；
“上传GitHub”和“授予开源使用权”不是同一件事。

## 资料

`examples/notices`是专为本项目编写的虚构测试资料，不代表真实政策。
学校通知的权属属于相应权利人，用户只授权私下交给委托方，
本说明不提供公开转载学校资料的授权。公开源码不包含真实通知。

## 模型与依赖

使用公开模型 `BAAI/bge-small-zh-v1.5`，固定revision：
`7999e1d3359715c523056ef9478215996d62a620`。
模型README标注MIT许可；下载器保留模型README，本源码包不分发模型权重。
来源：https://huggingface.co/BAAI/bge-small-zh-v1.5

Python依赖通过官方分发渠道安装，遵守各包自带的许可与版权说明。
主要依赖包括FastAPI、Uvicorn、HTTPX、pypdf、BeautifulSoup、
NumPy、PyTorch、Sentence Transformers和Transformers。
本文件不是第三方组件的重新授权；修改或再分发依赖时应保留其许可文件。
