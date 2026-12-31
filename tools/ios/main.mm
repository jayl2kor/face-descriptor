#include "live_bench.h"
#import <UIKit/UIKit.h>
#import <dispatch/dispatch.h>

// The same synchronous replay as fd_live_bench. There is one calling queue
// and one SDK worker. Only completed measurements are sent to the UI.
static NSDictionary* measure(NSInteger edge, NSInteger slots, BOOL paced, NSURL* file) {
    NSBundle* bundle = NSBundle.mainBundle;
    NSString* det = [bundle pathForResource:@"yunet" ofType:@"fd"];
    NSString* mesh = [bundle pathForResource:@"mesh" ofType:@"fd"];
    NSString* input = [bundle pathForResource:@"input" ofType:@"nv12"];
    if (!det || !mesh || !input)
        return nil;
    FILE* stream = std::fopen(file.fileSystemRepresentation, "wb");
    if (!stream)
        return nil;
    NSString* length = @(slots).stringValue;
    const char* args[] = {"FDReplay",
                          det.fileSystemRepresentation,
                          mesh.fileSystemRepresentation,
                          input.fileSystemRepresentation,
                          "3840",
                          "2160",
                          "0",
                          edge == 320 ? "320" : "480",
                          length.UTF8String,
                          paced ? "30" : "0",
                          "10",
                          "2",
                          "10",
                          "every"};
    NSProcessInfo* info = NSProcessInfo.processInfo;
    NSInteger before = info.thermalState;
    int status = fd_replay(sizeof(args) / sizeof(*args), args, stream);
    if (std::fclose(stream) || status)
        return nil;
    NSData* json = [NSData dataWithContentsOfURL:file];
    if (!json)
        return nil;
    NSMutableDictionary* r = [NSJSONSerialization JSONObjectWithData:json
                                                             options:NSJSONReadingMutableContainers
                                                               error:nullptr];
    if (!r)
        return nil;
    r[@"thermal_before"] = @(before);
    r[@"thermal_after"] = @(info.thermalState);
    r[@"os"] = info.operatingSystemVersionString;
    r[@"low_power_mode"] = @(info.lowPowerModeEnabled);
    r[@"foreground_only"] = @YES;
#ifdef FD_REPLAY_TUNED
    r[@"tune_a10"] = @YES;
#else
    r[@"tune_a10"] = @NO;
#endif
    NSData* report = [NSJSONSerialization dataWithJSONObject:r
                                                     options:NSJSONWritingPrettyPrinted
                                                       error:nullptr];
    return [report writeToURL:file atomically:YES] ? r : nil;
}

@interface ReplayController : UIViewController
@end

@implementation ReplayController {
    UISegmentedControl* _size;
    UISegmentedControl* _mode;
    UIButton* _run;
    UIButton* _share;
    UITextView* _result;
    NSURL* _file;
    BOOL _interrupted;
}

- (void)viewDidLoad {
    [super viewDidLoad];
    self.view.backgroundColor = UIColor.systemBackgroundColor;
    UILabel* title = [UILabel new];
    title.text = @"4K NV12 · 10명 × 106점";
    title.font = [UIFont preferredFontForTextStyle:UIFontTextStyleTitle2];
    _size = [[UISegmentedControl alloc] initWithItems:@[ @"320 × 192", @"480 × 288" ]];
    _size.selectedSegmentIndex = 0;
    _mode = [[UISegmentedControl alloc] initWithItems:@[ @"연속 300", @"30fps 300", @"30fps 3600" ]];
    _mode.selectedSegmentIndex = 1;
    _run = [UIButton buttonWithType:UIButtonTypeSystem];
    [_run setTitle:@"CPU 2스레드 측정 시작" forState:UIControlStateNormal];
    [_run addTarget:self action:@selector(run) forControlEvents:UIControlEventTouchUpInside];
    _share = [UIButton buttonWithType:UIButtonTypeSystem];
    [_share setTitle:@"결과 JSON 공유" forState:UIControlStateNormal];
    [_share addTarget:self action:@selector(share) forControlEvents:UIControlEventTouchUpInside];
    _share.enabled = NO;
    _result = [UITextView new];
    _result.editable = NO;
    _result.font = [UIFont monospacedDigitSystemFontOfSize:15 weight:UIFontWeightRegular];
    _result.text =
        @"4K 시험 영상의 모든 프레임을 처리합니다.\n측정 중에는 앱을 화면에 유지하세요.\n"
        @"랜드마크 10ms와 SDK 메모리 4MB를 함께 검사합니다.\n검출을 포함한 전체 시간도 표시합니다.";
    UIStackView* stack =
        [[UIStackView alloc] initWithArrangedSubviews:@[ title, _size, _mode, _run, _result, _share ]];
    stack.axis = UILayoutConstraintAxisVertical;
    stack.spacing = 14;
    stack.translatesAutoresizingMaskIntoConstraints = NO;
    [self.view addSubview:stack];
    UILayoutGuide* safe = self.view.safeAreaLayoutGuide;
    [NSLayoutConstraint activateConstraints:@[
        [stack.leadingAnchor constraintEqualToAnchor:safe.leadingAnchor constant:16],
        [stack.trailingAnchor constraintEqualToAnchor:safe.trailingAnchor constant:-16],
        [stack.topAnchor constraintEqualToAnchor:safe.topAnchor constant:18],
        [stack.bottomAnchor constraintEqualToAnchor:safe.bottomAnchor constant:-12]
    ]];
    [NSNotificationCenter.defaultCenter addObserver:self
                                           selector:@selector(paused:)
                                               name:UIApplicationWillResignActiveNotification
                                             object:nil];
}

- (void)paused:(NSNotification*)note {
    _interrupted = YES;
}

- (void)run {
    _interrupted = NO;
    _run.enabled = _size.enabled = _mode.enabled = _share.enabled = NO;
    UIApplication.sharedApplication.idleTimerDisabled = YES;
    NSInteger edge = _size.selectedSegmentIndex ? 480 : 320;
    NSInteger mode = _mode.selectedSegmentIndex;
    NSInteger slots = mode == 2 ? 3600 : 300;
    _result.text = @"측정 중입니다. 초기화와 첫 호출은 따로 기록합니다.";
    NSString* name = [NSString stringWithFormat:@"FDReplay-%@.json", NSUUID.UUID.UUIDString];
    NSURL* file = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:name]];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
      @autoreleasepool {
          NSDictionary* r = measure(edge, slots, mode != 0, file);
          dispatch_async(dispatch_get_main_queue(), ^{
            UIApplication.sharedApplication.idleTimerDisabled = NO;
            self->_run.enabled = self->_size.enabled = self->_mode.enabled = YES;
            if (self->_interrupted || !r) {
                self->_result.text = self->_interrupted ? @"앱이 중단되었습니다. 다시 측정하세요."
                                                        : @"측정 실패. 모델과 입력 파일을 확인하세요.";
                return;
            }
            self->_file = file;
            self->_share.enabled = YES;
            NSArray *wall = r[@"wall_ms"], *arrival = r[@"arrival_ms"], *marks = r[@"landmarks_ms"];
            NSString* verdict = [r[@"landmarks_and_memory_pass"] boolValue] ? @"통과" : @"미달";
            self->_result.text = [NSString
                stringWithFormat:
                    @"랜드마크 10ms · SDK 4MB  %@\n"
                    @"전원 106점  %@ / %@ 프레임\n랜드마크 10ms 이내  %@ 프레임\n"
                    @"SDK 모델과 작업 공간  %@ 바이트\n\n"
                    @"랜드마크 첫 호출  %.2f ms\n랜드마크 P95  %.2f ms\n랜드마크 최대  %.2f ms\n\n"
                    @"초기화  %.2f ms\n검출 포함 첫 호출  %.2f ms\n"
                    @"검출 포함 P95  %.2f ms\n입력 기준 10ms 이내  %@ 프레임\n"
                    @"입력 기준 P95  %.2f ms\n입력 기준 최대  %.2f ms\n처리량  %.2f fps",
                    verdict, r[@"all_106_frames"], r[@"slots"], r[@"all_landmarks_within_10ms"],
                    r[@"sdk_bytes"], [r[@"first_landmarks_ms"] doubleValue], [marks[2] doubleValue],
                    [marks[4] doubleValue], [r[@"setup_ms"] doubleValue],
                    [r[@"first_call_ms"] doubleValue], [wall[2] doubleValue], r[@"all_106_within_10ms"],
                    [arrival[2] doubleValue], [arrival[4] doubleValue], [r[@"fps"] doubleValue]];
          });
      }
    });
}

- (void)share {
    UIActivityViewController* sheet = [[UIActivityViewController alloc] initWithActivityItems:@[ _file ]
                                                                        applicationActivities:nil];
    sheet.popoverPresentationController.sourceView = _share;
    sheet.popoverPresentationController.sourceRect = _share.bounds;
    [self presentViewController:sheet animated:YES completion:nil];
}
@end

@interface ReplayApp : UIResponder <UIApplicationDelegate>
@property(nonatomic, strong) UIWindow* window;
@end
@implementation ReplayApp
- (BOOL)application:(UIApplication*)application didFinishLaunchingWithOptions:(NSDictionary*)options {
    self.window = [[UIWindow alloc] initWithFrame:UIScreen.mainScreen.bounds];
    self.window.rootViewController = [ReplayController new];
    [self.window makeKeyAndVisible];
    return YES;
}
@end

int main(int argc, char** argv) {
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass(ReplayApp.class));
    }
}
