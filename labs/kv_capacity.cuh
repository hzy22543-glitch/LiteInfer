#pragma once
// Cache 分配、KV 写入、Attention 读跨度、共享内存和调试分数必须使用同一容量。
// 旧练习使用 8，只有 check_model.sh smoke 将所有编译单元统一切到 17。
#ifdef LLMA_SMOKE
constexpr int CAP=17;
#else
constexpr int CAP=8;
#endif
