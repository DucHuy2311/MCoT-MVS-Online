# Chạy thử với ba truy vấn Toptee

[Manifest mẫu](fashioniq_toptee_queries.json) chứa ba truy vấn FashionIQ validation. Mỗi truy vấn có mã ảnh tham chiếu, mã ảnh đích và câu chỉnh sửa. Script tải dữ liệu lấy ảnh theo mã từ [FashionIQ Images trên Kaggle](https://www.kaggle.com/datasets/thichuy/fashion-iq-images).

Từ thư mục gốc repo trên RunPod, chuẩn bị bộ ảnh rồi chạy ba truy vấn khi GPU đang trống.

```bash
export MCOT_DATA_DIR="${MCOT_DATA_DIR:-/workspace/mcot-data}"
bash server/run.sh setup data --images-only
MCOT_QUERY_FILE="$PWD/sample_data/fashioniq_toptee_queries.json" \
  MCOT_CASES=3b-gptq MCOT_QWEN_VRAM_REPEATS=1 \
  bash server/run.sh benchmark-qwen --evaluate
```

Lần chạy mẫu có 15 lượt đo định dạng và 3 lượt VRAM. Launcher in đường dẫn kết quả trong `/workspace/mcot-results/` theo mặc định. Để xem số liệu đã đo mà không chạy mô hình, mở [notebook kết quả A40](../notebooks/qwen_a40_results.ipynb).
