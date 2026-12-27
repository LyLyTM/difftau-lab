# difftau-lab

Mô hình exact nhỏ của **gradient qua sự kiện tiếp xúc cứng**, lấy cảm hứng
từ abstract của DiffTau (arXiv:2612.40433, nộp 24/12/2026): khi chạm đất,
vận tốc và lực tiếp xúc nhảy vọt; khi bắt đầu/kết thúc trượt, ma sát nhảy
dù vận tốc liên tục; thay đổi nhỏ của trạng thái làm *thời điểm sự kiện*
dịch chuyển và đổi toàn bộ chuyển động sau đó. Mô phỏng theo bước thời
gian giấu độ dịch này nên gradient đóng băng thời điểm sự kiện bị sai;
ma trận saltation truyền gradient đúng qua từng sự kiện, cho cả actor lẫn
critic.

Lab này **không tái lập** HalfCheetah hay số liệu của bài báo (chỉ đọc
abstract). Nó hình thức hoá chính cơ chế trong số học hữu tỉ exact
(`Fraction`, thư viện chuẩn thuần):

- **Bóng nảy**: chạm đất tại `tau`, vận tốc `v- -> -e·v-`. Jacobian đúng
  qua sự kiện là ma trận saltation
  `S = [[-e, 0], [-(1+e)g/v-, -e]]`; đóng băng thời điểm sự kiện thay
  `S` bằng Jacobian reset `diag(1, -e)`.
- **Chạm đất + trượt + dính**: sau chạm đất dẻo, ma sát trượt hãm chuyển
  động ngang tới khi dính.
- **Trượt -> dính / dính -> trượt**: vận tốc (hoặc gia tốc) liên tục tại
  sự kiện.
- **Actor/critic**: bước gradient theo gradient đóng băng so gradient
  đúng; critic bậc hai khớp giá trị so khớp giá trị + gradient.

## Chạy

```bash
python3 -m unittest discover -s tests   # 19 test
python3 -m benchmarks.run               # 10 bảng exact
```

## Phát hiện chính (exact, trong mô hình này)

1. **Đóng băng thời điểm sự kiện sai dấu thường xuyên**: census 900 lần
   nảy đơn (lưới `tau, v0, g, e, T-tau` hữu tỉ), gradient `dx_T/dv0`
   đóng băng sai tương đối >1% ở **784/900 (87,1%)** trường hợp — và mọi
   trường hợp sai >1% đều sai >10% — **đảo dấu 370/900 (41,1%)**, sai
   tương đối tệ nhất 45 lần. Đảo dấu cần hệ số phục hồi: `e=0` đảo
   0/180, `e=1/4` 39/180, `e=1/2` 82/180, `e=3/4` 129/180, `e=1`
   120/180. Ví dụ chuẩn (`tau=2, e=1/2, T=9/4`): đúng `dx/dv0 = -0,75`,
   đóng băng `+1,875` — actor bước theo gradient đóng băng làm return
   **giảm** 0,4375 -> 0,2847, bước theo gradient đúng tăng lên 0,4919.
2. **Saltation đổi cả dấu độ nhạy vị trí**: `S[0][0] = -e`, không phải 1.
   Ngay sau thời điểm chạm danh định, thả từ cao hơn thì bóng đã nảy
   sớm hơn nên *thấp hơn* quỹ đạo danh định. Đóng băng giữ `dx/dx0 = 1`
   mãi mãi; đúng thì tại ví dụ trên `dx/dx0 = -0,3125` (e=1/2).
3. **Nhiều lần nảy + nghỉ Zeno**: `e=3/4`, bóng nghỉ tại t=7 sau vô hạn
   lần nảy; Jacobian đúng -> ma trận 0 (trạng thái cuối không còn phụ
   thuộc điều kiện đầu), còn chuỗi đóng băng giữ `dx/dx0 = 1` và
   `dx/dv0 -> 7/25` — nó không bao giờ biết bóng đã dừng. Trước đó sai
   số cũng lớn dần theo số sự kiện (T=4, 3 lần nảy: đúng -0,0469, đóng
   băng +0,3496).
4. **Đạo hàm nhảy khi horizon cắt qua sự kiện**: `dx_T/dv0` có giới hạn
   trái `+tau` và giới hạn phải `-e·tau` (bước nhảy `-(1+e)tau`; ví dụ
   tau=2, e=1/2: +2 -> -1). Gradient đóng băng liên tục giả tạo qua
   điểm này. Hệ quả thực tế: sai phân hữu hạn với horizon trùng đúng
   một sự kiện đo trung bình hai phía, không phải đạo hàm nào cả.
5. **Chạm đất lướt (grazing) làm saltation nổ**: phần tử
   `-(1+e)g/v-` và `dtau/dx0 = -1/v-` cùng tỉ lệ nghịch vận tốc chạm;
   `v- = -1/32` cho `S[1][0] = 96`. Gần grazing, sự kiện sắp xuất hiện/
   biến mất và gradient đúng lớn thật — không phải lỗi số.
6. **Chỉ vi phân chạm đất mới bắt được phụ thuộc chéo**: vị trí ngang
   cuối phụ thuộc vận tốc dọc ban đầu *chỉ* qua thời điểm chạm đất
   (chạm muộn hơn = ít thời gian ma sát hơn). Đúng: `dx/dvy0` từ 0,25
   (T=3/2) tới 1,50 (đã dính, T=5); đóng băng và "chỉ vi phân sự kiện
   dính" đều cho **đúng 0**. Ngược lại `dx/dvx` và `dx/da_fric` thì
   chuỗi đóng băng lại exact — sai số tập trung đúng vào hướng mà thời
   điểm sự kiện mang thông tin.
7. **Sự kiện vận tốc liên tục thì đóng băng exact**: trượt -> dính và
   dính -> trượt (gia tốc liên tục khi lực vượt ngưỡng) có số hạng hiệu
   chỉnh saltation bằng 0; census 39/39 trường hợp gradient đóng băng
   bằng gradient đúng. Điều kiện quyết định không phải "có sự kiện"
   mà là trường vector có nhảy qua sự kiện hay không, và nhảy theo
   hướng nào so với mặt guard.
8. **Critic khớp giá trị không đảm bảo gradient**: return có kink
   `V(s) = max(0,s)^2/2`, critic bậc hai khớp giá trị cho MSE giá trị
   0,01605 nhưng MSE gradient 0,10743. Thêm số hạng khớp gradient
   (lambda=4) giảm MSE gradient còn 0,09494 nhưng MSE giá trị tăng hơn
   gấp đôi lên 0,03623; lambda quá lớn (64) lại làm cả hai tệ đi so
   lambda=16. Trong cơ sở hàm nghèo này, khớp gradient là đánh đổi
   thật, không phải cải thiện miễn phí — giới hạn nằm ở khả năng biểu
   đạt của critic quanh kink.
9. **Sai phân hữu hạn xác nhận saltation**: tại điểm chuẩn, FD hội tụ
   về gradient đúng (sai số 3,7e-10 ở h=1e-4) trong khi cách gradient
   đóng băng đúng 1,5000 ở mọi h — sai số đóng băng là sai số mô hình,
   không thu nhỏ theo bước.

## Giới hạn

Một chiều, tiếp xúc cứng tức thời, hệ số phục hồi/ma sát hằng, không có
độ tuân thủ (compliance), không nhiễu, critic là đa thức bậc hai trên
return kink một biến. Số liệu của bài báo gốc (sai số tương đối trung vị
dưới 1e-7, return 8114 so SAC/PPO/SHAC) là khẳng định của tác giả, chưa
tái lập ở đây.

## Hướng v0.2

Đọc toàn văn đối chiếu cách DiffTau tính thời điểm sự kiện và saltation
cho tiếp xúc nhiều điểm; tiếp xúc tuân thủ (lò xo-giảm chấn) làm trơn
bước nhảy; hai chân luân phiên chạm đất với guard phụ thuộc trạng thái
chân kia; critic cơ sở giàu hơn quanh kink; actor nhiều bước với gradient
saltation so đóng băng trên cùng ngân sách mẫu.

## English summary

Exact rational toy models of gradients through hard-contact events,
inspired by the DiffTau abstract (arXiv:2612.40433). A bouncing ball's
true Jacobian across touchdown is the saltation matrix
`[[-e, 0], [-(1+e)g/v-, -e]]`; freezing event times (what time-stepping
simulators effectively do) gets the sign of `dx_T/dv0` wrong in 370/900
census cases and is off by more than 1% in 784/900. After Zeno rest the
true Jacobian is zero while the frozen chain still claims `dx/dx0 = 1`.
Horizontal stopping position depends on vertical initial velocity only
through touchdown time, so frozen and stick-only gradients give exactly
zero there. Continuous-velocity events (slide-to-stick, stick-to-slip)
are the exception: the saltation correction vanishes and freezing is
exact (39/39 census). A value-fitted quadratic critic on a kinked return
has small value error but large gradient error; adding gradient fitting
trades one against the other. Standard library only; 19 tests, 10 exact
benchmark tables.
