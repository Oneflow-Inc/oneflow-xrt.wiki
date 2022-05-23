| :-:                   | XLA      | TENSORRT | OPENVINO |
| --------------------- | -------- | -------- | -------- |
| adam_update           | &#10004; |          |          |
| add_n                 | &#10004; | &#10004; | &#10004; |
| batch_gather          | &#10004; |          |          |
| bias_add              | &#10004; | &#10004; |          |
| broadcast_add         | &#10004; | &#10004; |          |
| broadcast_div         | &#10004; | &#10004; |          |
| broadcast_div_grad    |          | &#10004; |          |
| broadcast_like        |          | &#10004; |          |
| broadcast_min         |          |          |          |
| broadcast_mul         | &#10004; | &#10004; |          |
| broadcast_sub         | &#10004; | &#10004; |          |
| cast                  | &#10004; |          |          |
| concat                |          | &#10004; | &#10004; |
| conv2d                |          | &#10004; | &#10004; |
| conv_data_grad        |          | &#10004; |          |
| deconv2d              |          | &#10004; |          |
| gather                | &#10004; |          |          |
| gelu                  | &#10004; |          |          |
| gelu_grad             | &#10004; |          |          |
| identity              | &#10004; | &#10004; |          |
| layer_norm            | &#10004; |          |          |
| layer_norm_grad       | &#10004; |          |          |
| layer_norm_param_grad | &#10004; |          |          |
| leaky_relu            |          | &#10004; | &#10004; |
| matmul                | &#10004; | &#10004; | &#10004; |
| multiply              |          | &#10004; |          |
| normalization         |          | &#10004; | &#10004; |
| pad                   |          | &#10004; |          |
| pad_grad              |          | &#10004; |          |
| prelu                 |          | &#10004; |          |
| prelu_grad            |          | &#10004; |          |
| reduce_mean           |          | &#10004; |          |
| reduce_sum            | &#10004; | &#10004; |          |
| relu                  |          | &#10004; | &#10004; |
| reshape               | &#10004; | &#10004; | &#10004; |
| reshape_like          | &#10004; | &#10004; |          |
| rsqrt                 | &#10004; | &#10004; |          |
| scalar_add            | &#10004; | &#10004; |          |
| scalar_div            | &#10004; | &#10004; |          |
| scalar_mul            | &#10004; | &#10004; |          |
| scalar_pow            | &#10004; | &#10004; |          |
| scalar_pow_grad       |          | &#10004; |          |
| scalar_sub            |          | &#10004; |          |
| sigmoid               | &#10004; | &#10004; |          |
| sigmoid_v2            |          | &#10004; |          |
| softmax               | &#10004; | &#10004; |          |
| softmax_grad          | &#10004; |          |          |
| sqrt                  | &#10004; | &#10004; |          |
| sqrt_grad             |          | &#10004; |          |
| square_sum            | &#10004; |          |          |
| tanh                  | &#10004; | &#10004; |          |
| tanh_grad             | &#10004; |          |          |
| tf_avg_pool_2d        |          | &#10004; |          |
| tf_max_pool_2d        |          | &#10004; |          |
| top_k                 |          | &#10004; |          |
| transpose             | &#10004; | &#10004; |          |
| upsample_nearest      |          |          | &#10004; |