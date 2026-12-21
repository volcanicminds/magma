// Compiles the engine's kernel sources, assembled as engine/src/gpu.m does, once per Metal language
// version, and prints whether each compile succeeds and the first error line when it does not, with
// the device's Apple GPU families. The result holds for
// the compiler of the macOS it runs on. Build and run (a sandbox may hide the Metal device):
//   clang -fobjc-arc -o <out> engine/tools/msl_floor.m -framework Metal -framework Foundation
//   <out> engine/kernels
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) { fprintf(stderr, "usage: msl_floor <kernel dir>\n"); return 2; }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { fprintf(stderr, "no Metal device\n"); return 1; }
        NSString *dir = [NSString stringWithUTF8String:argv[1]];
        NSError *e = nil;
        NSArray<NSString *> *names = [[[NSFileManager defaultManager] contentsOfDirectoryAtPath:dir error:&e]
            sortedArrayUsingSelector:@selector(compare:)];
        if (!names) { fprintf(stderr, "cannot list %s\n", argv[1]); return 1; }
        NSMutableString *source = [NSMutableString string];
        for (NSString *ext in @[ @"h", @"metal" ])
            for (NSString *name in names) {
                if (![name.pathExtension isEqualToString:ext]) continue;
                NSString *text = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:name]
                                                           encoding:NSUTF8StringEncoding error:&e];
                if (!text) { fprintf(stderr, "cannot read %s\n", name.UTF8String); return 1; }
                [source appendFormat:@"// file %@\n%@\n", name, text];
            }
        printf("device %s, apple7 %d, apple8 %d, apple9 %d\n", device.name.UTF8String,
               [device supportsFamily:MTLGPUFamilyApple7], [device supportsFamily:MTLGPUFamilyApple8],
               [device supportsFamily:MTLGPUFamilyApple9]);
        struct { const char *label; MTLLanguageVersion v; } vers[] = {
            {"3.0", MTLLanguageVersion3_0}, {"3.1", MTLLanguageVersion3_1}, {"3.2", MTLLanguageVersion3_2},
            {"4.0", MTLLanguageVersion4_0}, {"default", 0},
        };
        for (size_t i = 0; i < sizeof vers / sizeof vers[0]; i++) {
            MTLCompileOptions *o = nil;
            if (vers[i].v) { o = [MTLCompileOptions new]; o.languageVersion = vers[i].v; }
            e = nil;
            id<MTLLibrary> lib = [device newLibraryWithSource:source options:o error:&e];
            NSString *first = @"";
            if (!lib) {
                for (NSString *line in [e.localizedDescription componentsSeparatedByString:@"\n"])
                    if ([line containsString:@"error:"]) { first = line; break; }
            }
            printf("msl %s: %s %s\n", vers[i].label, lib ? "ok" : "FAIL", first.UTF8String);
        }
    }
    return 0;
}
