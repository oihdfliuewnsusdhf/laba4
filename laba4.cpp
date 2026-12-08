#include <mpi.h>
#include <iostream>
#include <vector>
#include <random>
#include <iomanip>
#include <cmath>
#include <string>
#include <algorithm>
#include <climits>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

using namespace std;

// обчислення одного елемента полінома варіант 9:
// C[i] = 0.018*A[i]^4 - 0.028*A[i]^3*B[i] + 0.036*A[i]^2*B[i]^2 - 0.012*A[i]*B[i]^3 + 0.025*B[i]^4
inline double computePoly(double a, double b) {
    double a2 = a * a;
    double a3 = a2 * a;
    double a4 = a2 * a2;
    double b2 = b * b;
    double b3 = b2 * b;
    double b4 = b2 * b2;

    return 0.018 * a4
        - 0.028 * a3 * b
        + 0.036 * a2 * b2
        - 0.012 * a * b3
        + 0.025 * b4;
}

// перевірка вводу цілого числа в межах [minVal..maxVal]
int readInt(const string& prompt, int minVal, int maxVal) {
    while (true) {
        cout << prompt << flush;
        string line;
        if (!getline(cin, line)) {
            return -1; //  вихід при закритті вводу
        }

        size_t start = line.find_first_not_of(" \t\r\n");
        if (start == string::npos) {
            cout << "Помилка: порожній ввід. Спробуйте ще раз.\n" << flush;
            continue;
        }
        size_t end = line.find_last_not_of(" \t\r\n");
        string trimmed = line.substr(start, end - start + 1);

        try {
            size_t pos = 0;
            long long val = stoll(trimmed, &pos);
            if (pos == trimmed.size() && val >= minVal && val <= maxVal) {
                return static_cast<int>(val);
            }
        }
        catch (...) {
        }

        cout << "Помилка: введіть ціле число у межах [" << minVal << ".." << maxVal << "].\n" << flush;
    }
}

void runBenchmark(int N, int rank, int size) {
    // рахуємо скільки елементів і з яким зміщенням віддати кожному процесу
    vector<int> sendcounts(size);
    vector<int> displs(size);
    int base = N / size;
    int rem = N % size;

    for (int r = 0; r < size; ++r) {
        sendcounts[r] = base + (r < rem ? 1 : 0);
        displs[r] = (r == 0) ? 0 : (displs[r - 1] + sendcounts[r - 1]);
    }
    int local_n = sendcounts[rank];

    // повні масиви створюємо тільки на 0-му процесі
    vector<double> A, B, C_seq, C_par;
    double sum_seq = 0.0;
    double t_seq = 0.0;

    if (rank == 0) {
        A.resize(N);
        B.resize(N);
        C_seq.resize(N);
        C_par.resize(N);

        // фіксований сід, щоб на всіх запусках були однакові числа
        mt19937 rng(42);
        uniform_real_distribution<double> dist(-10.0, 10.0);

        for (int i = 0; i < N; ++i) {
            A[i] = round(dist(rng) * 100.0) / 100.0;
            B[i] = round(dist(rng) * 100.0) / 100.0;
        }

        // 1. Послідовне обчислення
        double t_seq_start = MPI_Wtime();
        for (int i = 0; i < N; ++i) {
            C_seq[i] = computePoly(A[i], B[i]);
            sum_seq += C_seq[i];
        }
        t_seq = MPI_Wtime() - t_seq_start;
    }

    // локальні масиви для кожного процесу
    vector<double> local_A(local_n);
    vector<double> local_B(local_n);
    vector<double> local_C(local_n);

    // синхронізація всіх процесів перед початком заміру паралельної версії
    MPI_Barrier(MPI_COMM_WORLD);
    double t_par_start = MPI_Wtime();

    // 2. Роздаємо частини масивів A і B процесам
    MPI_Scatterv(
        rank == 0 ? A.data() : nullptr,
        sendcounts.data(),
        displs.data(),
        MPI_DOUBLE,
        local_A.data(),
        local_n,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    MPI_Scatterv(
        rank == 0 ? B.data() : nullptr,
        sendcounts.data(),
        displs.data(),
        MPI_DOUBLE,
        local_B.data(),
        local_n,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    // 3. Обчислення полінома на кожному процесі
    double t_comp_start = MPI_Wtime();
    double local_sum = 0.0;
    for (int i = 0; i < local_n; ++i) {
        local_C[i] = computePoly(local_A[i], local_B[i]);
        local_sum += local_C[i];
    }
    double local_comp_time = MPI_Wtime() - t_comp_start;

    // 4. Збираємо загальну суму і готовий масив C на 0-й процес
    double sum_par = 0.0;
    MPI_Reduce(&local_sum, &sum_par, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    MPI_Gatherv(
        local_C.data(),
        local_n,
        MPI_DOUBLE,
        rank == 0 ? C_par.data() : nullptr,
        sendcounts.data(),
        displs.data(),
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    MPI_Barrier(MPI_COMM_WORLD);
    double t_par_total = MPI_Wtime() - t_par_start;

    double t_comp_max = 0.0;
    MPI_Reduce(&local_comp_time, &t_comp_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // 5. Вивід результатів
    if (rank == 0) {
        double t_comm = max(0.0, t_par_total - t_comp_max);
        double speedup_total = (t_par_total > 0.0) ? (t_seq / t_par_total) : 0.0;
        double speedup_comp = (t_comp_max > 0.0) ? (t_seq / t_comp_max) : 0.0;

        cout << "\n============================================================\n";
        cout << " Тест для N = " << N << " | Процесів MPI: " << size << "\n";
        cout << "============================================================\n";

        // перші 5 елементів для ручної перевірки за формулою
        cout << "Перші 5 елементів (для перевірки):\n";
        cout << fixed << setprecision(4);
        int preview = min(N, 5);
        for (int i = 0; i < preview; ++i) {
            cout << "  i=" << i
                << " | A=" << setw(6) << A[i]
                << " | B=" << setw(6) << B[i]
                << " | C_seq=" << setw(11) << C_seq[i]
                << " | C_par=" << setw(11) << C_par[i] << "\n";
        }

        cout << "\nКонтрольна сума:\n";
        cout << fixed << setprecision(6);
        cout << "  Послідовна сума: " << sum_seq << "\n";
        cout << "  Паралельна сума: " << sum_par << "\n";

        cout << "\nЗаміри часу:\n";
        cout << fixed << setprecision(6);
        cout << "  Послідовна версія: " << t_seq << " с\n";
        cout << "  MPI чисті обчислення: " << t_comp_max << " с"
            << " | Прискорення: " << setprecision(2) << speedup_comp << "x\n";
        cout << fixed << setprecision(6);
        cout << "  MPI пересилка даних: " << t_comm << " с\n";
        cout << "  MPI повний час: " << t_par_total << " с"
            << " | Прискорення: " << setprecision(2) << speedup_total << "x\n" << flush;
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

#ifdef _WIN32
    if (rank == 0) {
        SetConsoleOutputCP(1251);
        SetConsoleCP(1251);
    }
#endif

    MPI_Barrier(MPI_COMM_WORLD);

    while (true) {
        int choice = 0;
        if (rank == 0) {
            cout << "\n============================================================\n";
            cout << " Лабораторна робота №4 (MPI) | Варіант 9\n";
            cout << "============================================================\n";
            cout << "1. Вказати свій розмір N\n";
            cout << "2. Серія тестів (10 000, 100 000, 1 000 000)\n";
            cout << "0. Вихід\n";
            choice = readInt("Вибір: ", 0, 2);
        }

        // розсилаємо вибір меню всім процесам
        MPI_Bcast(&choice, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (choice <= 0) {
            break;
        }
        else if (choice == 1) {
            int customN = 0;
            if (rank == 0) {
                customN = readInt("Введіть розмірність N: ", 1, INT_MAX);
            }
            MPI_Bcast(&customN, 1, MPI_INT, 0, MPI_COMM_WORLD);
            if (customN < 1) {
                break;
            }
            runBenchmark(customN, rank, size);
        }
        else if (choice == 2) {
            vector<int> sizes = { 10000, 100000, 1000000 };
            for (int n : sizes) {
                runBenchmark(n, rank, size);
            }
        }
    }

    MPI_Finalize();
    return 0;
}
