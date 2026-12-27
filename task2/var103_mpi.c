#include <mpi.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/stat.h>

#ifndef OPEN_MPI
#error "This program requires Open MPI"
#endif

#ifndef N
#define N 66               // размер сетки, можно задать при сборке через -DN=130
#endif
#define RESERVES 2         // число резервных процессов
#define CHECKPOINT_EVERY 5 // через сколько итераций сохраняться

const int itmax = 100;
const double maxeps = 1e-8;

int rank, size, workers, work_rank, start_row, rows;
MPI_Comm work = MPI_COMM_NULL;
double (*A)[N] = NULL;
double (*B)[N] = NULL;

typedef struct {
    int n, workers, step, ready;
    double eps, maxeps;
    uint64_t checksum;
} Checkpoint;

const char *checkpoint_files[] = {"checkpoint0.bin", "checkpoint1.bin"};

void stop(const char *message)
{
    fprintf(stderr, "rank %d: %s\n", rank, message);
    MPI_Abort(MPI_COMM_WORLD, 1);
    exit(1);
}

void check(int error)
{
    if (error == MPI_SUCCESS) return;
    char message[MPI_MAX_ERROR_STRING];
    int length;
    MPI_Error_string(error, message, &length);
    stop(message);
}

// проверяем, что операция действительно передала все элементы
void check_count(MPI_Status *status, MPI_Datatype type, int expected)
{
    int count;
    check(MPI_Get_count(status, type, &count));
    if (count != expected) stop("неполная операция ввода-вывода");
}

uint64_t checksum(const void *data, size_t bytes)
{
    // так при чтении можно обнаружить повреждённый блок
    const unsigned char *p = data;
    uint64_t sum = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < bytes; ++i) {
        sum ^= p[i];
        sum *= UINT64_C(1099511628211);
    }
    return sum;
}

void init(void)
{
    memset(A, 0, (size_t)(rows + 4) * sizeof(*A));
    memset(B, 0, (size_t)rows * sizeof(*B));
    for (int i = 0; i < rows; ++i)
        for (int j = 1; j < N - 1; ++j)
            A[i + 2][j] = 1.0 + start_row + i + j;
}

// заново распределяем те же участки между оставшимися процессами
void create_workers(int slot)
{
    free(A);
    free(B);
    A = B = NULL;
    if (work != MPI_COMM_NULL) check(MPI_Comm_free(&work));
    check(MPI_Comm_split(MPI_COMM_WORLD, slot >= 0 ? 0 : MPI_UNDEFINED,
                         slot >= 0 ? slot : 0, &work));
    if (work == MPI_COMM_NULL) return;

    check(MPI_Comm_rank(work, &work_rank));
    rows = (N - 2) / workers + (work_rank < (N - 2) % workers);
    start_row = 1 + work_rank * ((N - 2) / workers);
    start_row += work_rank < (N - 2) % workers ? work_rank : (N - 2) % workers;
    // в A по две соседние строки с каждой стороны, в B только свои
    A = calloc((size_t)(rows + 4), sizeof(*A));
    B = calloc((size_t)rows, sizeof(*B));
    if (!A || !B) stop("не удалось выделить массивы");
    init();
}

void relax(void)
{
    MPI_Request requests[4];
    int count = 0;
    // сначала выдаём обмены в обе стороны, затем ждём их завершения
    if (work_rank > 0)
        check(MPI_Irecv(A[0], 2 * N, MPI_DOUBLE, work_rank - 1, 11, work, &requests[count++]));
    if (work_rank < workers - 1)
        check(MPI_Irecv(A[rows + 2], 2 * N, MPI_DOUBLE, work_rank + 1, 10, work, &requests[count++]));
    if (work_rank > 0)
        check(MPI_Isend(A[2], 2 * N, MPI_DOUBLE, work_rank - 1, 10, work, &requests[count++]));
    if (work_rank < workers - 1)
        check(MPI_Isend(A[rows], 2 * N, MPI_DOUBLE, work_rank + 1, 11, work, &requests[count++]));
    check(MPI_Waitall(count, requests, MPI_STATUSES_IGNORE));

    for (int i = 2; i < rows + 2; ++i) {
        int global_row = start_row + i - 2;
        if (global_row < 2 || global_row >= N - 2) continue;
        for (int j = 2; j < N - 2; ++j)
            B[i - 2][j] = (A[i - 2][j] + A[i - 1][j] + A[i + 2][j] + A[i + 1][j] +
                            A[i][j - 2] + A[i][j - 1] + A[i][j + 2] + A[i][j + 1]) / 8.0;
    }
}

double resid(void)
{
    double local_eps = 0, eps;
    for (int i = 0; i < rows; ++i)
        for (int j = 1; j < N - 1; ++j) {
            double diff = fabs(A[i + 2][j] - B[i][j]);
            if (diff > local_eps) local_eps = diff;
            // как в исходнике, внутренний край после первого шага нулевой
            A[i + 2][j] = B[i][j];
        }
    check(MPI_Allreduce(&local_eps, &eps, 1, MPI_DOUBLE, MPI_MAX, work));
    return eps;
}

MPI_Offset data_offset(void)
{
    return (MPI_Offset)sizeof(Checkpoint) + (MPI_Offset)workers * (MPI_Offset)sizeof(uint64_t);
}

MPI_Offset block_offset(void)
{
    return data_offset() + (MPI_Offset)(start_row - 1) * (MPI_Offset)sizeof(*A);
}

void save_checkpoint(int step, double eps)
{
    // заголовок, суммы блоков, затем сами строки сетки
    Checkpoint header = {0};
    header.n = N;
    header.workers = workers;
    header.step = step;
    header.eps = eps;
    header.maxeps = maxeps;
    MPI_File file;
    MPI_Status status;
    int header_bytes = work_rank == 0 ? (int)sizeof(header) : 0;
    check(MPI_File_open(work, "checkpoint.tmp", MPI_MODE_CREATE | MPI_MODE_WRONLY,
                        MPI_INFO_NULL, &file));
    check(MPI_File_set_size(file, 0));
    check(MPI_File_set_size(file, data_offset() + (MPI_Offset)(N - 2) * (MPI_Offset)sizeof(*A)));
    check(MPI_File_write_at_all(file, 0, &header, header_bytes, MPI_BYTE, &status));
    check_count(&status, MPI_BYTE, header_bytes);

    uint64_t sum = checksum(A[2], (size_t)rows * sizeof(*A));
    check(MPI_File_write_at_all(file, (MPI_Offset)sizeof(header) + (MPI_Offset)work_rank * 8,
                                &sum, 1, MPI_UINT64_T, &status));
    check_count(&status, MPI_UINT64_T, 1);
    check(MPI_File_write_at_all(file, block_offset(), A[2], rows * N, MPI_DOUBLE, &status));
    check_count(&status, MPI_DOUBLE, rows * N);
    check(MPI_File_sync(file));
    check(MPI_Barrier(work));

    // заголовок с готовностью записывается последним
    header.ready = 1;
    header.checksum = checksum(&header, offsetof(Checkpoint, checksum));
    check(MPI_File_write_at_all(file, 0, &header, header_bytes, MPI_BYTE, &status));
    check_count(&status, MPI_BYTE, header_bytes);
    check(MPI_File_sync(file));
    check(MPI_File_close(&file));
    check(MPI_Barrier(work));
    int ok = 1;
    if (work_rank == 0)
        ok = rename("checkpoint.tmp", checkpoint_files[(step / CHECKPOINT_EVERY) % 2]) == 0;
    check(MPI_Bcast(&ok, 1, MPI_INT, 0, work));
    if (!ok) stop("не удалось сохранить контрольную точку");
}

int read_header(const char *name, Checkpoint *header)
{
    int exists = 0;
    if (work_rank == 0) {
        struct stat st;
        exists = stat(name, &st) == 0 && S_ISREG(st.st_mode);
    }
    check(MPI_Bcast(&exists, 1, MPI_INT, 0, work));
    if (!exists) return 0;
    MPI_File file;
    MPI_Offset size_bytes;
    check(MPI_File_open(work, name, MPI_MODE_RDONLY, MPI_INFO_NULL, &file));
    check(MPI_File_get_size(file, &size_bytes));
    if (size_bytes != data_offset() + (MPI_Offset)(N - 2) * (MPI_Offset)sizeof(*A)) {
        check(MPI_File_close(&file));
        return 0;
    }
    check(MPI_File_read_at_all(file, 0, header, (int)sizeof(*header), MPI_BYTE, MPI_STATUS_IGNORE));
    check(MPI_File_close(&file));
    int valid = header->n == N && header->workers == workers && header->ready == 1 &&
                header->step > 0 && header->step <= itmax && header->maxeps == maxeps &&
                isfinite(header->eps) && header->eps >= 0 &&
                header->checksum == checksum(header, offsetof(Checkpoint, checksum));
    check(MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, work));
    return valid;
}

int load_checkpoint(int *step, double *eps)
{
    Checkpoint headers[2] = {{0}};
    int valid[2];
    for (int i = 0; i < 2; ++i) valid[i] = read_header(checkpoint_files[i], &headers[i]);
    // сначала пробуем новую точку, при повреждении берём предыдущую
    int first = valid[1] && (!valid[0] || headers[1].step > headers[0].step) ? 1 : 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
        int i = attempt == 0 ? first : 1 - first;
        if (!valid[i]) continue;
        MPI_File file;
        MPI_Status status;
        uint64_t saved_sum;
        check(MPI_File_open(work, checkpoint_files[i], MPI_MODE_RDONLY, MPI_INFO_NULL, &file));
        check(MPI_File_read_at_all(file, (MPI_Offset)sizeof(Checkpoint) + (MPI_Offset)work_rank * 8,
                                   &saved_sum, 1, MPI_UINT64_T, &status));
        check_count(&status, MPI_UINT64_T, 1);
        check(MPI_File_read_at_all(file, block_offset(), A[2], rows * N, MPI_DOUBLE, &status));
        check_count(&status, MPI_DOUBLE, rows * N);
        check(MPI_File_close(&file));
        int correct = saved_sum == checksum(A[2], (size_t)rows * sizeof(*A));
        check(MPI_Allreduce(MPI_IN_PLACE, &correct, 1, MPI_INT, MPI_MIN, work));
        if (!correct) continue;
        *step = headers[i].step;
        *eps = headers[i].eps;
        return 1;
    }
    return 0;
}

double verify(void)
{
    // результат пишется распределённо, без сбора полной сетки на корне
    MPI_File file;
    MPI_Status status;
    check(MPI_File_open(work, "result.bin", MPI_MODE_CREATE | MPI_MODE_WRONLY,
                        MPI_INFO_NULL, &file));
    check(MPI_File_set_size(file, (MPI_Offset)(N - 2) * (MPI_Offset)sizeof(*A)));
    check(MPI_File_write_at_all(file, (MPI_Offset)(start_row - 1) * (MPI_Offset)sizeof(*A),
                                A[2], rows * N, MPI_DOUBLE, &status));
    check_count(&status, MPI_DOUBLE, rows * N);
    check(MPI_File_close(&file));
    double local_sum = 0, sum;
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < N; ++j)
            local_sum += A[i + 2][j] * (start_row + i + 1) * (j + 1) / ((double)N * N);
    check(MPI_Allreduce(&local_sum, &sum, 1, MPI_DOUBLE, MPI_SUM, work));
    return sum;
}

int main(int argc, char **argv)
{
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
    check(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    check(MPI_Comm_size(MPI_COMM_WORLD, &size));
    const char *scenario = argc == 2 ? argv[1] : "normal";
    int fail_steps[2] = {-1, -1};
    int restart = strcmp(scenario, "restart") == 0;
    int valid = argc <= 2;
    // отказы до первого сохранения и после сохранений
    if (!strcmp(scenario, "before")) fail_steps[0] = CHECKPOINT_EVERY / 2;
    else if (!strcmp(scenario, "after")) fail_steps[0] = CHECKPOINT_EVERY + 1;
    else if (!strcmp(scenario, "repeat")) {
        fail_steps[0] = CHECKPOINT_EVERY + 1;
        fail_steps[1] = 2 * CHECKPOINT_EVERY + 1;
    } else if (strcmp(scenario, "normal") && !restart) valid = 0;
    workers = size - RESERVES;
    valid = valid && workers >= 1 && workers <= (N - 2) / 2 &&
            N >= 5 && N <= 32768 && CHECKPOINT_EVERY > 0 && RESERVES >= 0;
    if (!valid) {
        if (rank == 0)
            fprintf(stderr, "Запуск: jacobi [normal|before|after|repeat|restart]\n"
                    "Нужны рабочие процессы с минимум двумя строками и %d резервов\n", RESERVES);
        MPI_Finalize();
        return 2;
    }
    int ready = 1;
    if (!restart && rank == 0) {
        // прежние точки и результат не перезаписываем новым расчётом
        const char *files[] = {checkpoint_files[0], checkpoint_files[1], "result.bin"};
        for (int i = 0; i < 3; ++i) {
            struct stat st;
            if (stat(files[i], &st) == 0 || errno != ENOENT) ready = 0;
        }
        if (!ready)
            fprintf(stderr, "В папке уже есть результаты или она недоступна. "
                    "Используйте restart или другую папку\n");
    }
    check(MPI_Bcast(&ready, 1, MPI_INT, 0, MPI_COMM_WORLD));
    if (!ready) {
        MPI_Finalize();
        return 2;
    }
    // slot задаёт участок сетки, -1 означает ожидание без вычислений
    int slot = rank < workers ? rank : -1;
    int root = 0, used = 0, next_failure = 0, step = 0, last_saved = 0, result = 0;
    double eps = HUGE_VAL;
    create_workers(slot);
    check(MPI_Barrier(MPI_COMM_WORLD));
    double started = MPI_Wtime();

    if (restart) {
        int found = work != MPI_COMM_NULL ? load_checkpoint(&step, &eps) : 0;
        check(MPI_Bcast(&found, 1, MPI_INT, root, MPI_COMM_WORLD));
        check(MPI_Bcast(&step, 1, MPI_INT, root, MPI_COMM_WORLD));
        check(MPI_Bcast(&eps, 1, MPI_DOUBLE, root, MPI_COMM_WORLD));
        if (!found) {
            if (rank == 0) fprintf(stderr, "Нет корректной контрольной точки\n");
            result = 2;
            goto finish;
        }
        last_saved = step;
        if (rank == 0) printf("Восстановление с итерации %d\n", step);
    }

    while (1) {
        if (next_failure < 2 && step == fail_steps[next_failure]) {
            if (used == RESERVES) {
                if (rank == 0) fprintf(stderr, "Резервные процессы закончились\n");
                result = 2;
                goto finish;
            }
            int replacement = workers + used;
            if (rank == 0) printf("Сбой после итерации %d: процесс %d заменён процессом %d\n",
                                   step, root, replacement);
            // резерв получает участок отказавшего процесса
            if (rank == root) slot = -1;
            if (rank == replacement) slot = 0;
            root = replacement;
            ++used;
            ++next_failure; // уже случившийся отказ при откате не повторяется
            create_workers(slot);
            // все рабочие процессы откатываются к одной контрольной точке
            int found = work != MPI_COMM_NULL ? load_checkpoint(&step, &eps) : 0;
            check(MPI_Bcast(&found, 1, MPI_INT, root, MPI_COMM_WORLD));
            check(MPI_Bcast(&step, 1, MPI_INT, root, MPI_COMM_WORLD));
            check(MPI_Bcast(&eps, 1, MPI_DOUBLE, root, MPI_COMM_WORLD));
            if (!found) {
                if (last_saved > 0) {
                    if (rank == 0) fprintf(stderr, "Сохранённые точки повреждены\n");
                    result = 2;
                    goto finish;
                }
                if (work != MPI_COMM_NULL) init();
                step = 0;
                eps = HUGE_VAL;
            }
            last_saved = step;
            if (rank == 0) printf("Продолжаем с итерации %d\n", step);
            continue;
        }
        // отказ на последнем шаге тоже должен быть обработан
        if (step == itmax || (step > 0 && eps < maxeps)) break;
        if (work != MPI_COMM_NULL) { relax(); eps = resid(); }
        check(MPI_Bcast(&eps, 1, MPI_DOUBLE, root, MPI_COMM_WORLD));
        ++step;
        if (rank == 0) printf("it=%4d eps=%.12g\n", step, eps);
        if (step % CHECKPOINT_EVERY == 0) {
            if (work != MPI_COMM_NULL) save_checkpoint(step, eps);
            check(MPI_Barrier(MPI_COMM_WORLD));
            last_saved = step;
            if (rank == 0) printf("Контрольная точка: итерация %d\n", step);
        }
    }
    if (next_failure < 2 && fail_steps[next_failure] >= 0) {
        if (rank == 0) fprintf(stderr, "Расчёт завершился раньше запланированного сбоя\n");
        result = 2;
        goto finish;
    }
    double sum = work != MPI_COMM_NULL ? verify() : 0;
    check(MPI_Bcast(&sum, 1, MPI_DOUBLE, root, MPI_COMM_WORLD));
    // время самого медленного процесса, включая сохранения и запись результата
    double elapsed = MPI_Wtime() - started, total_time;
    check(MPI_Reduce(&elapsed, &total_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
    if (rank == 0) {
        printf("Time=%.9f s\n", total_time);
        printf("S=%.12g, итераций=%d, замен=%d\n", sum, step, used);
    }
finish:
    free(A);
    free(B);
    if (work != MPI_COMM_NULL) check(MPI_Comm_free(&work));
    MPI_Finalize();
    return result;
}
