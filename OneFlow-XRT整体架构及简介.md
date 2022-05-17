# OneFlow-XRT (X-Runtime)

OneFlow-XRT是一个同时支持多个第三方计算引擎的OneFlow运行时加速库，目前已经集成了TensorFlow XLA、Nvidia TensorRT和Intel OpenVINO等多个后端计算引擎。其中XLA全面支持训练和预测，TensorRT和OpenVINO主要支持预测以及部分算子支持训练。对于同一个计算图，XRT允许多个计算引擎联合使用，以获得更好的加速效果。

不同的后端引擎支持不同的后端硬件，比如XLA支持CPU和Nvidia GPU，但TensorRT仅支持Nvidia GPU。

OneFlow-XRT的整体架构如下，

<img width="1046" alt="截屏2022-05-17 下午3 54 32" src="https://user-images.githubusercontent.com/13991173/168759503-a3ebda4b-af4c-4415-883a-8eb1c7814359.png">


## 划分计算子图(Partition)

根据计算图中每个计算节点是否支持被后端引擎编译，对device、SBP等属性一致的节点进行聚合，被聚合的节点被新的节点（XRT Launch节点）折叠后并在节点内进行子图重建，同时生成子图执行需要的配置信息，包括执行引擎、device、计算精度等。

子图划分是自动完成的，但可以通过设置以下选项来调整子图划分的结果。

  - cluster_minimum_nodes

    指定每个子图合并的节点的最小数量。当划分的子图包含的节点数量小于该值时，则该子图会被释放。

  - cluster_ignore_pipeline

    节点在合并时可能会互相破坏依赖，导致节点的执行时机发生改变。可以指定`cluster_ignore_pipeline=False`来规避该行为，确保合并后节点的执行时机不变，同时`cluster_ignore_pipeline=False`可能会导致合并的子图变小，将导致后端引擎丧失一些优化机会。


## Executable的生成和执行(Build and Run Executable)

在runtime阶段，每个计算子图都可以被编译成一个与引擎相关的Executable，编译的Executable会被缓存起来重复使用。

对于静态shape的子图，由于缓存机制，每个子图只需要在运行时编译一次。对于包含动态shape的子图，则可能每次运行时都需要重新编译，因此如果计算图中包含较多动态shape的节点，暂时不建议使用XRT。XRT支持用户设置`force_compile`强制让后端引擎重新编译Executable。

Executable执行时会分别调用对应的后端引擎提供的执行接口，执行完成后返回计算结果。为了减少显存占用和达到in-place计算的目的，XRT的后端引擎直接复用了OneFlow为输入和输出分配的内存。对于GPU，执行接口调用是异步的，而对于CPU，执行接口调用是同步的。

- 临时内存管理

  目前XLA是通过自动增长的buffer内存池来管理临时内存的，并支持复用输出的buffer。TensorRT可以通过选项`max_workspace_size`来设置临时buffer的最大字节数。

- max batch size

  TensorRT在执行时需要指定最大支持的batch size，可以通过选项`max_batch_size`来设置。

  当然，如果在运行时实际的batch size超过了设置的最大batch size，则XRT允许TensorRT的Executable自动调整max batch size并正确执行，但是自动调整max batch size会带来一定的运行开销。

