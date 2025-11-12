echo "请指定目标受试者编号："
read RealSub

# 验证输入是否为整数
if ! [[ $RealSub =~ ^[1-9]+$ ]]; then
    echo "错误：您的输入有误，受试者编号只能为1-9"
else
  echo 'Subject ' $RealSub 'start'
  python ./main.py --n_targetSub $RealSub
  echo 'Subject ' $RealSub 'done'
fi

read -p "Press Enter to exit"