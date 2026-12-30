import sys,onnx
from onnx import helper,TensorProto as T
m=onnx.load(sys.argv[1]);si=onnx.shape_inference.infer_shapes(m)
ty={v.name:v.type.tensor_type.elem_type for v in list(si.graph.value_info)+list(si.graph.input)+list(si.graph.output)}
ty.update({i.name:i.data_type for i in m.graph.initializer})
out=[];n=0
for d in m.graph.node:
    if d.op_type in('MatMul','Gemm') and all(ty.get(i)==T.FLOAT16 for i in d.input if i):
        n+=1;ins=[]
        for k,i in enumerate(d.input):
            c=f'{d.output[0]}_c{k}';out.append(helper.make_node('Cast',[i],[c],to=T.FLOAT));ins.append(c)
        o=d.output[0];d.input[:]=ins;d.output[0]=o+'_f32';out.append(d);out.append(helper.make_node('Cast',[o+'_f32'],[o],to=T.FLOAT16))
    else: out.append(d)
del m.graph.node[:];m.graph.node.extend(out);onnx.checker.check_model(m);onnx.save(m,sys.argv[2]);print('rewritten',n)
